"""One persistent inference worker, private stdin/stdout pipes, no server port."""
import sys

if __name__ == "__main__":
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr

import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
import msgpack
import numpy as np
import sentencepiece as spm
import torch
from transformers.initialization import no_init_weights
from lerobot.policies.pi05.modeling_pi05 import PI05Config, PI05Policy
from lerobot.policies.pi05 import modeling_pi05 as pi

MODEL = "assets/pi05_libero_base"
ASSETS = Path("assets")


class Policy:
    def __init__(self):
        cfg = PI05Config.from_pretrained(MODEL, local_files_only=True)
        cfg.device = "cuda"
        cfg.dtype = "bfloat16"
        cfg.opg_scale = 1.
        cfg.use_ccr = False
        cfg.compile_model = False
        with no_init_weights():
            self.policy = PI05Policy.from_pretrained(MODEL, config=cfg, strict=True,
                                                     local_files_only=True).eval()
        self.cfg = cfg
        self.net = self.policy.model
        self.tok = spm.SentencePieceProcessor(model_file=str(ASSETS/"paligemma_tokenizer.model"))
        stats = json.loads((ASSETS/"norm_stats.json").read_text())["norm_stats"]
        self.norm = {k: tuple(np.array(v[q], dtype=np.float32) for q in ("q01", "q99"))
                     for k, v in stats.items()}
        assert cfg.chunk_size == 50 and cfg.num_inference_steps == cfg.n_action_steps == 10
        assert self.net.config is cfg and len(cfg.image_features) == 3

    def text(self, task, state):
        lo, hi = self.norm["state"]
        s = (state-lo)*2/(hi-lo+1e-6)-1
        bins = np.digitize(s, bins=np.linspace(-1,1,257)[:-1])-1
        sequence = " ".join(map(str,bins))
        prompt = f"Task: {task}, State: {sequence};\nAction: "
        ids = self.tok.encode(prompt, add_bos=True)
        assert len(ids) < self.cfg.tokenizer_max_length
        ids += [0] * (self.cfg.tokenizer_max_length-len(ids))
        t = torch.tensor([ids], device="cuda", dtype=torch.long)
        return t, t.ne(0)

    @torch.inference_mode()
    def predict(self, image, state, task, method, seed, chunk):
        t0 = time.perf_counter()
        x = torch.from_numpy(image.copy()).to("cuda").permute(0,3,1,2).float()/255.
        imgs, masks = self.policy._preprocess_images(
            {"observation.images.image":x[:1], "observation.images.image2":x[1:]})
        tokens, valid = self.text(task, state)
        self.cfg.opg_scale = {"Base":1., "OPG-state":2., "OPG-full":2.}[method]
        gen = torch.Generator(device="cuda").manual_seed(seed * 1000 + chunk)
        noise = torch.randn((1, 50, 32), generator=gen, device="cuda", dtype=torch.float32)
        noise_tag = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()[:16]
        orig = self.net.embed_prefix
        vanilla = pi.apply_opg
        changes = []
        reference = []

        def prefix(images, imasks, ids, pad):
            if method != "Base":
                assert ids.shape[0] == 2 and not pad[1].any() and not ids[1].any()
                if method == "OPG-state":
                    # Replace the zeroed second prompt with the empty task and the
                    # identical discretized real state, recomputing valid positions.
                    ids[1:], pad[1:] = self.text("", state)
                reference.append(hashlib.sha256(ids[1].cpu().numpy().tobytes()).hexdigest()[:16])
            return orig(images, imasks, ids, pad)

        def hook(vf, v0, scale):
            out = vanilla(vf, v0, scale)
            changes.append((out-vf)[0,:10,:7].float().norm())
            return out

        with patch.object(self.net, "embed_prefix", prefix), patch.object(pi, "apply_opg", hook):
            raw = self.net.sample_actions(imgs, masks, tokens, valid, noise=noise)[0,:10,:7]
        assert len(changes) == (0 if method=="Base" else 10)
        lo, hi = self.norm["actions"]
        actions = (raw.float().cpu().numpy()+1)*.5*(hi-lo+1e-6)+lo
        assert np.isfinite(actions).all()
        latency = (time.perf_counter()-t0)*1000
        return dict(actions=actions.tolist(), ms=latency, noise=noise_tag,
                    reference=reference[0] if reference else None,
                    shift=torch.stack(changes).mean().item() if changes else 0.,
                    peak_gb=torch.cuda.max_memory_allocated()/2**30)


def main():
    policy = Policy()
    if "--test" in sys.argv:
        img = np.zeros((2,256,256,3),np.uint8)
        s = np.array([-.2,0,1.17,3.14,0,-.083,.038,-.038],np.float32)
        for m in ("Base","OPG-state","OPG-full","Base"):
            result = policy.predict(img,s,"pick up the cookie box and place it on the plate",m,5101,0)
            print(m, result["actions"][0],result["ms"],result["shift"],result["noise"],flush=True)
        return
    print("policy ready", flush=True)
    while size := sys.stdin.buffer.read(4):
        job = msgpack.unpackb(sys.stdin.buffer.read(int.from_bytes(size, "little")), raw=False)
        images = np.frombuffer(job.pop("frames"), np.uint8).reshape((2,256,256,3))
        job["state"] = np.array(job["state"],np.float32)
        result = policy.predict(images, **job)
        payload = msgpack.packb(result, use_bin_type=True)
        wire.write(len(payload).to_bytes(4, "little") + payload)
        wire.flush()


if __name__ == "__main__":
    main()
