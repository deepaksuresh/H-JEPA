import torch
from torch.nn import functional as F


def _config_get(config, key, default=None):
    """Read an optional mapping key without OmegaConf's exception-based get path."""
    return config[key] if key in config.keys() else default


def _loss_components(loss_cfg):
    keys = loss_cfg.keys()
    components = {
        name: loss_cfg[name]
        for name in ("embed", "pixel", "proprio")
        if name in keys
    }
    return components or {"embed": loss_cfg}


def _loss_term_enabled(component_cfg, name):
    keys = component_cfg.keys()
    if name == "pred" and name not in keys:
        return True
    if name not in keys:
        return False
    return bool(_config_get(component_cfg[name], "enabled", False))


def _loss_term_weight(component_cfg, name):
    if name == "pred" and name not in component_cfg.keys():
        return 1.0
    return float(_config_get(component_cfg[name], "weight", 1.0))


def _component_key(component, level):
    if component == "embed":
        return f"embed_{level}"
    return f"{component}_embed_{level}"


def _component_loss_key(loss_name, component, level_suffix):
    if component == "embed":
        return f"{loss_name}_loss{level_suffix}"
    return f"{loss_name}_loss_{component}{level_suffix}"


def _sigreg_module_name(component, level):
    if component == "embed":
        return f"sigreg_level{level}"
    return f"sigreg_{component}_level{level}"


def _pred_component(pred, output, level, component):
    # Fusion-level predictions are [pixel | proprio] along the channel dim (2 for patch
    # tokens, last otherwise).
    if component == "embed":
        return pred
    pixel_embed = output[f"pixel_embed_{level}"]
    dim = 2 if pixel_embed.ndim >= 5 else -1
    pixel_size = pixel_embed.size(dim)
    if component == "pixel":
        return pred.narrow(dim, 0, pixel_size)
    return pred.narrow(dim, pixel_size, pred.size(dim) - pixel_size)


def _stride_heads_cfg(cfg, level):
    """The level's stride_heads config block (empty without heads)."""
    return _config_get(cfg[f"level{level}"], "stride_heads") or {}


def _stride_head_detach(cfg, level):
    """Whether the level's stride heads detach backbone states and lower action tokens.

    False by default, so checkpoints saved without the attribute behave as before. The
    stride configs set ``detach: true`` for stop-gradient heads, whose losses train only
    their own modules.
    """
    value = _config_get(_stride_heads_cfg(cfg, level), "detach", False)
    if not isinstance(value, bool):
        raise ValueError(
            f"level{level}.stride_heads.detach must be a boolean; got {value!r}."
        )
    return value


def _stride_head_strides(cfg, level):
    """Strides (in steps of the level below) of the level's stride heads; empty without heads."""
    level_cfg = cfg[f"level{level}"]
    strides = [int(stride) for stride in _config_get(_stride_heads_cfg(cfg, level), "strides") or []]
    if not strides:
        _stride_head_detach(cfg, level)  # still validate a mistyped flag
        return strides
    if level == 1 or "action_encoder" not in level_cfg:
        raise ValueError(
            f"level{level}.stride_heads needs a level that pools the actions of the level below "
            "with an action encoder."
        )
    if int(_config_get(level_cfg, "window_size", 1)) != 1 or _config_get(level_cfg.wm, "use_proprio", False):
        raise ValueError(
            f"level{level}.stride_heads requires window_size=1 and wm.use_proprio=false at level {level}."
        )
    level_stride = int(_config_get(level_cfg, "stride", 1))
    if len(set(strides)) != len(strides) or any(
        stride < level_stride or stride % level_stride for stride in strides
    ):
        raise ValueError(
            f"level{level}.stride_heads.strides must be distinct multiples of the level's stride "
            f"({level_stride}), so that a head's states lie on the level's time steps; got {strides}."
        )
    return strides


def _teacher_forcing_pred(model, emb, act_emb, history_size):
    """Predict every next state of the history from the true states up to it."""
    return model.predict(emb[:, :history_size], act_emb[:, :history_size])


def hjepa_forward(self, batch, stage, cfg, *, normalize_batch):
    """Encode HJEPA inputs, predict next states, and compute per-level losses."""
    normalize_batch(batch)

    output = self.model.encode_hierarchical(batch)

    total_loss = None
    for level in range(1, int(cfg.num_levels) + 1):
        level_suffix = f"_level{level}"
        level_cfg = cfg[f"level{level}"]
        history_size = int(level_cfg.wm.history_size)
        rollout_n = int(_config_get(level_cfg.wm, "rollout_n", 1))
        rollout_loss_weight = float(_config_get(level_cfg.wm, "rollout_loss_weight", 1.0))
        jepa = self.model.get_level(level)
        emb = output[f"embed_{level}"]
        act_emb = output[f"action_{level}"]

        nsteps = _config_get(level_cfg.wm, "nsteps", None)
        if nsteps is not None:
            pred_passes = jepa.parallel_unroll(emb, act_emb, int(nsteps))
            pred_emb = pred_passes.mean(dim=0)[:, 1:]
            tgt_emb = emb[:, 1:]
        elif rollout_n == 1:
            teacher_pred = _teacher_forcing_pred(jepa, emb, act_emb, history_size)
            pred_emb = teacher_pred
            tgt_emb = emb[:, 1 : history_size + 1]
        else:
            teacher_pred = _teacher_forcing_pred(jepa, emb, act_emb, history_size)
            rollout = emb[:, :history_size]
            for step in range(rollout_n):
                pred_step = jepa.predict(
                    rollout[:, -history_size:], act_emb[:, step : step + history_size]
                )[:, -1:]
                rollout = torch.cat([rollout, pred_step], dim=1)
            pred_emb = rollout[:, history_size:]
            tgt_emb = emb[:, history_size : history_size + rollout_n]

        with torch.no_grad():
            output[f"mse_loss{level_suffix}"] = F.mse_loss(pred_emb, tgt_emb)
            output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(pred_emb, tgt_emb)
            output[f"dim_mean_loss{level_suffix}"] = tgt_emb.mean()
            output[f"dim_std_loss{level_suffix}"] = tgt_emb.std()
            output[f"dim_min_loss{level_suffix}"] = tgt_emb.min()
            output[f"dim_max_loss{level_suffix}"] = tgt_emb.max()

        level_loss = None
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            component_emb = output[_component_key(component, level)]
            component_loss = None
            tgt_component = (
                component_emb.detach()
                if _config_get(level_cfg.wm, "detach_pred_target", False)
                else component_emb
            )

            if _loss_term_enabled(component_cfg, "pred") and nsteps is not None:
                # Position 0 is the re-injected ground truth: score frames 1..T only, as teacher forcing.
                pred_component = _pred_component(pred_passes, output, level, component)[:, :, 1:]
                pred_loss = F.mse_loss(pred_component, tgt_component[:, 1:].unsqueeze(0).expand_as(pred_component))
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss
            elif _loss_term_enabled(component_cfg, "pred"):
                teacher_forcing_loss = F.mse_loss(
                    _pred_component(teacher_pred, output, level, component),
                    tgt_component[:, 1 : history_size + 1],
                )
                output[_component_loss_key("teacher_forcing", component, level_suffix)] = (
                    teacher_forcing_loss
                )
                if rollout_n == 1:
                    pred_loss = teacher_forcing_loss
                else:
                    rollout_loss = F.mse_loss(
                        _pred_component(pred_emb, output, level, component),
                        tgt_component[:, history_size : history_size + rollout_n],
                    )
                    output[_component_loss_key("rollout", component, level_suffix)] = rollout_loss
                    if history_size > 1:
                        pred_loss = teacher_forcing_loss + rollout_loss_weight * rollout_loss
                    else:
                        pred_loss = rollout_loss_weight * rollout_loss
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

            if _loss_term_enabled(component_cfg, "sigreg"):
                sigreg = getattr(self, _sigreg_module_name(component, level))
                sigreg_loss = sigreg(component_emb.flatten(2).transpose(0, 1))
                output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                component_loss = (
                    weighted_sigreg_loss
                    if component_loss is None
                    else component_loss + weighted_sigreg_loss
                )

            if component_loss is None:
                continue
            output[f"{component}_loss{level_suffix}"] = component_loss
            level_loss = component_loss if level_loss is None else level_loss + component_loss

        action_sigreg_coeff = float(_config_get(level_cfg, "action_sigreg_coeff", 0.0))
        if action_sigreg_coeff > 0:
            action_sigreg_loss = getattr(self, _sigreg_module_name("action", level))(
                act_emb[:, : emb.size(1) - 1].transpose(0, 1)
            )
            output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
            level_loss = level_loss + action_sigreg_coeff * action_sigreg_loss

        idm_coeff = float(_config_get(level_cfg, "idm_coeff", 0.0))
        if idm_coeff > 0:
            idm_loss = jepa.idm_loss_fn(emb, act_emb)
            output[f"idm_loss{level_suffix}"] = idm_loss
            level_loss = level_loss + idm_coeff * idm_loss

        stride_heads = getattr(jepa, "stride_heads", {})
        for stride, head in stride_heads.items():
            head_emb = output[f"stride{stride}_embed_{level}"]
            head_pred = _teacher_forcing_pred(
                head, head_emb, output[f"stride{stride}_action_{level}"], history_size
            )
            head_tgt = (
                head_emb.detach()
                if _config_get(level_cfg.wm, "detach_pred_target", False)
                else head_emb
            )
            head_loss = F.mse_loss(head_pred, head_tgt[:, 1 : history_size + 1])
            output[_component_loss_key(f"stride{stride}", "embed", level_suffix)] = head_loss
            head_weight = float(
                _config_get(_config_get(level_cfg, "stride_heads", {}), "weight", 1.0)
            ) / len(stride_heads)
            level_loss = level_loss + head_weight * head_loss

        if level_loss is None:
            continue
        output[f"loss{level_suffix}"] = level_loss
        if level_loss.isnan():
            raise ValueError(f"NaN loss encountered at level {level}!")
        total_loss = level_loss if total_loss is None else total_loss + level_loss

    output["loss"] = total_loss

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)

    return output


def create_world_model(cfg):
    from loss import InverseDynamicsLoss, InverseDynamicsModel, SIGReg
    from models.encoders.build_encoder import build_encoder
    from models.encoders.seq_encoder import SequenceEncoder, SequenceMLPEncoder
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder, ProjectedPredictor, StridePredictor
    from models.module import Embedder, build_projector
    from models.predictors.predictors import ARPredictor, CausalTransformerPredictor

    def build_dynamics(level, embed_dim, hidden_dim, stride=None):
        """Predictor, action encoder (with its queue size) and action embedding of a level.
        stride: None for the level's own modules, else the stride of a stride head."""
        level_cfg = cfg[f"level{level}"]
        predictor_cfg = dict(level_cfg.predictor)
        if predictor_cfg.pop("type", None) == "causal_transformer":
            predictor = CausalTransformerPredictor(input_dim=embed_dim, **predictor_cfg)
        else:
            predictor_projector_cfg = predictor_cfg.pop("projector")
            predictor = ProjectedPredictor(
                ARPredictor(
                    num_frames=level_cfg.wm.history_size,
                    input_dim=embed_dim,
                    output_dim=hidden_dim,
                    **predictor_cfg,
                ),
                build_projector(
                    predictor_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )

        action_encoder = None
        queue_size = 0
        if "action_encoder" in level_cfg:
            action_encoder_kwargs = dict(level_cfg.action_encoder)
            queue_size = int(action_encoder_kwargs.pop("queue_size", 0))
            if action_encoder_kwargs.pop("type", "sequence") == "mlp":
                action_encoder = SequenceMLPEncoder(
                    temporal_stride=int(_config_get(level_cfg, "stride", 1) if stride is None else stride),
                    **action_encoder_kwargs,
                )
            else:
                if stride is not None:
                    # A head pools `stride` actions of the level below per hop.
                    action_encoder_kwargs["max_chunk"] = max(
                        int(_config_get(action_encoder_kwargs, "max_chunk", stride)), stride
                    )
                action_encoder = SequenceEncoder(**action_encoder_kwargs)

        action_embed_kwargs = dict(_config_get(level_cfg, "action_embed", {}))
        if action_embed_kwargs.pop("type", None) == "identity":
            action_embed = torch.nn.Identity()
        else:
            if level == 1:
                action_embed_kwargs["input_dim"] = (
                    cfg.data.dataset.level1.frameskip * cfg.level1.wm.action_dim
                )
            action_embed_kwargs["emb_dim"] = embed_dim
            action_embed = Embedder(**action_embed_kwargs)

        return predictor, action_encoder, queue_size, action_embed

    jepas = []
    embed_dims = {}
    pixel_embed_dims = {}
    proprio_embed_dims = {}

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        target_length = int(level_cfg.wm.history_size) + int(_config_get(level_cfg.wm, "rollout_n", 1))
        stride_head_strides = _stride_head_strides(cfg, level)
        encoder_cfg = dict(level_cfg.encoder)
        encoder_projector_cfg = encoder_cfg.pop("projector")

        if _config_get(level_cfg.wm, "use_proprio", False):
            pixel_spec = encoder_cfg.pop("pixel_encoder")
            proprio_spec = encoder_cfg.pop("proprio_encoder")

            pixel_base_encoder, hidden_dim = build_encoder(
                dict(pixel_spec["encoder"]),
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            pixel_output_dim = int(_config_get(pixel_spec["projector"], "output_dim", hidden_dim))
            pixel_encoder = ProjectedEncoder(
                pixel_base_encoder,
                build_projector(
                    pixel_spec["projector"],
                    input_dim=hidden_dim,
                    output_dim=pixel_output_dim,
                ),
            )

            proprio_encoder_cfg = dict(proprio_spec["encoder"])
            proprio_encoder_cfg.setdefault("input_dim", int(level_cfg.wm.proprio_dim))
            proprio_encoder_cfg.setdefault("output_dim", int(level_cfg.wm.proprio_emb_dim))
            proprio_base_encoder, proprio_hidden_dim = build_encoder(
                proprio_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            proprio_output_dim = int(
                _config_get(proprio_spec["projector"], "output_dim", proprio_encoder_cfg["output_dim"])
            )
            proprio_encoder = ProjectedEncoder(
                proprio_base_encoder,
                build_projector(
                    proprio_spec["projector"],
                    input_dim=proprio_hidden_dim,
                    output_dim=proprio_output_dim,
                ),
            )

            hidden_dim = int(hidden_dim)
            embed_dim = int(_config_get(level_cfg.wm, "embed_dim", hidden_dim))
            pixel_embed_dims[level] = pixel_output_dim
            proprio_embed_dims[level] = proprio_output_dim
            encoder = FusionEncoder(
                pixel_encoder=pixel_encoder,
                proprio_encoder=proprio_encoder,
                projector=build_projector(
                    encoder_projector_cfg,
                    input_dim=pixel_output_dim + proprio_output_dim,
                    output_dim=embed_dim,
                ),
                proprio_key="proprio" if level == 1 else "proprio_input",
            )
        else:
            base_encoder, hidden_dim = build_encoder(
                encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            embed_dim = int(_config_get(level_cfg.wm, "embed_dim", hidden_dim))
            encoder = ProjectedEncoder(
                base_encoder,
                build_projector(
                    encoder_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )
        embed_dims[level] = embed_dim

        predictor, action_encoder, queue_size, action_embed = build_dynamics(
            level, embed_dim, hidden_dim
        )

        stride_heads = {}
        for stride in stride_head_strides:
            head_predictor, head_action_encoder, _, head_action_embed = build_dynamics(
                level, embed_dim, hidden_dim, stride
            )
            stride_heads[str(stride)] = StridePredictor(
                action_encoder=head_action_encoder,
                action_embed=head_action_embed,
                predictor=head_predictor,
                target_length=int(level_cfg.wm.history_size) + 1,
                detach_inputs=_stride_head_detach(cfg, level),
            )

        jepa = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_embed=action_embed,
            action_encoder=action_encoder,
            level=level,
            action_queue_size=queue_size,
            temporal_stride=int(_config_get(level_cfg, "stride", 1)),
            temporal_window_size=int(_config_get(level_cfg, "window_size", 1)),
            target_length=target_length,
            stride_heads=stride_heads,
        )

        if float(_config_get(level_cfg, "idm_coeff", 0.0)) > 0:
            jepa.idm_loss_fn = InverseDynamicsLoss(
                InverseDynamicsModel(
                    state_dim=embed_dim,
                    hidden_dim=int(level_cfg.idm.hidden_dim),
                    action_dim=int(level_cfg.predictor.action_dim),
                )
            )

        jepas.append(jepa)

    world_model = HJEPA(jepas=jepas)
    world_model.embed_dims = embed_dims
    world_model.pixel_embed_dims = pixel_embed_dims
    world_model.proprio_embed_dims = proprio_embed_dims

    losses = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            if not _loss_term_enabled(component_cfg, "sigreg"):
                continue
            sigreg_cfg = component_cfg.sigreg
            sigreg_kwargs = {
                k: v for k, v in sigreg_cfg.items() if k not in {"enabled", "weight"}
            }
            losses[_sigreg_module_name(component, level)] = SIGReg(**sigreg_kwargs)
        if float(_config_get(level_cfg, "action_sigreg_coeff", 0.0)) > 0:
            losses[_sigreg_module_name("action", level)] = SIGReg()

    return world_model, losses
