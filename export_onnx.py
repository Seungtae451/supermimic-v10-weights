"""Extract the actor from a v10 SuperMimic checkpoint and export one task slice to ONNX.

Run with the SuperMimic runtime (it needs `supermimic` importable):
  python export_onnx.py CHECKPOINT.pt {motion|velocity} OUT_DIR

Writes OUT_DIR/actor.pt (actor state_dict only), job.json, policy.onnx and
test_vectors.npz (64 random inputs with the PyTorch outputs, for checking a runtime).
The graph matches play.py / eval_velocity.py: identity obs normalization,
goal normalization baked in, tanh latent, actions clamped to +-100.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from supermimic.models import MultiEncoderAE
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

ckpt, task, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
assert task in ("motion", "velocity"), task
saved = torch.load(ckpt, map_location="cpu", weights_only=True)
sd, job = saved["actor"], saved["job"]
hidden = tuple(sd[f"decoder.{i}.weight"].shape[0] for i in range(0, 12, 3))
latent = sd["encoders.motion.12.weight"].shape[0]
obs_dim = sd["decoder.0.weight"].shape[1] - latent
goal_dim = sd[f"encoders.{task}.0.weight"].shape[1]
actor = MultiEncoderAE(
    obs_dim=obs_dim, action_dim=26, history_length=1, latent_dim=latent, hidden_dims=hidden,
    latent_bc_weight=0., slot_mix={task: 1.},
    task_specs=[TaskSpec("motion", sd["encoders.motion.0.weight"].shape[1], None), TaskSpec("velocity", 3, None)])
actor.obs_normalizer = torch.nn.Identity()  # v10 trains without obs normalization, so it is not saved
missing, unexpected = actor.load_state_dict(sd, strict=False)
assert not unexpected and all(k.startswith("obs_normalizer") for k in missing), (missing, unexpected)
actor.eval()


class Policy(torch.nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, obs, goal):
        z = torch.tanh(self.a.encoders[task](self.a.goal_normalizers[task](goal)))
        return self.a.decoder(torch.cat([z, obs], -1)).clamp(-100., 100.)


policy = Policy(actor).eval()
out.mkdir(parents=True, exist_ok=True)
goal_name = "goal" if task == "motion" else "command"
torch.onnx.export(policy, (torch.zeros(1, obs_dim), torch.zeros(1, goal_dim)), out / "policy.onnx",
                  opset_version=18, input_names=["obs", goal_name], output_names=["actions"],
                  dynamic_axes={}, dynamo=False)

g = torch.Generator().manual_seed(0)
obs, goal = torch.randn(64, obs_dim, generator=g), torch.randn(64, goal_dim, generator=g)
with torch.no_grad():
    ref = torch.cat([policy(obs[i:i + 1], goal[i:i + 1]) for i in range(64)])
    other = "velocity" if task == "motion" else "motion"
    goals = {task: goal, other: torch.zeros(64, actor.goal_normalizers[other]._mean.shape[1])}
    full = actor(build_actor_obs_td(goals, obs.unsqueeze(1))).clamp(-100., 100.)
assert torch.allclose(ref, full, atol=1e-5), float((ref - full).abs().max())  # same as the training forward

torch.save(sd, out / "actor.pt")
np.savez(out / "test_vectors.npz", obs=obs.numpy(), **{goal_name: goal.numpy()}, actions=ref.numpy())
meta = {k: v for k, v in job.items() if not isinstance(v, dict) or k == "slot_mix"}
meta.update(source_checkpoint=ckpt.name, iteration=saved["iteration"], task=task,
            obs_dim=obs_dim, goal_dim=goal_dim, latent_dim=latent, hidden_dims=list(hidden))
(out / "job.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", out, meta["iteration"], obs_dim, goal_dim)
