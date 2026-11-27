"""Fresh 200-epoch normal-only INP training, fixed batch 16, FP32 frozen cache."""
import sys, json, time, math, random, gc, shutil, argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = None
RUN = None
BACKBONE = None
from competition_model import build_model, reconstruction_loss, StableAdamW
from competition_data import NormalViewDataset

def write(name, value):
    path = RUN/name
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def encode(model, images):
    x = model.encoder.prepare_tokens(images)
    features = []
    for i, block in enumerate(model.encoder.blocks):
        if i > model.target_layers[-1]: break
        x = block(x)
        if i in model.target_layers:
            features.append(x[:, 1+model.encoder.num_register_tokens:, :])
    return torch.stack([model.fuse_feature(features)] + [
        model.fuse_feature([features[i] for i in group])
        for group in model.fuse_layer_encoder], dim=1)

def head(model, cached):
    x = cached[:, 0]
    batch, tokens, _ = x.shape
    side = math.isqrt(tokens)
    assert side*side == tokens
    proto = model.prototype_token
    for block in model.aggregation:
        proto = block(proto.unsqueeze(0).repeat(batch, 1, 1), x)
    gather = model.gather_loss(x, proto)
    for block in model.bottleneck: x = block(x)
    decoded = []
    for block in model.decoder:
        x = block(x, proto)
        decoded.append(x)
    decoded = decoded[::-1]
    targets = [cached[:, i+1].permute(0, 2, 1).reshape(batch, -1, side, side).contiguous()
               for i in range(len(model.fuse_layer_encoder))]
    outputs = [model.fuse_feature([decoded[i] for i in group]).permute(0, 2, 1)
               .reshape(batch, -1, side, side).contiguous() for group in model.fuse_layer_decoder]
    return targets, outputs, gather

def save_checkpoint(model, optimizer, generator, config, epoch, step):
    saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                 epoch=epoch, step=step, partial_epoch=False, loader_rng=generator.get_state(),
                 torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                 python_rng=random.getstate(), numpy_rng=np.random.get_state())
    tmp = RUN/'checkpoint_last.tmp'
    torch.save(saved, tmp)
    tmp.replace(RUN/'checkpoint_last.pt')
    if epoch+1 in (50, 100, 200):
        tmp = RUN/f'model_epoch_{epoch+1:03d}.tmp'
        torch.save({k: saved[k] for k in ('model', 'config', 'epoch', 'step')}, tmp)
        tmp.replace(tmp.with_suffix('.pt'))

def main():
    if RUN.exists(): raise FileExistsError('Use a fresh directory; original runs are immutable')
    RUN.mkdir(parents=True)
    start = time.time()
    torch.set_num_threads(4)
    random.seed(532482); np.random.seed(532482); torch.manual_seed(532482); torch.cuda.manual_seed_all(532482)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert shutil.disk_usage(RUN).free > 5*1024**3
    manifest = PACKAGE/'config/train_normal.json'
    records = json.loads(manifest.read_text())
    val = json.loads((PACKAGE/'config/val_normal.json').read_text())
    assert len(records) == 900 and len({r['group_folder'] for r in records}) == 900
    assert not {r['group_folder'] for r in records} & {r['group_folder'] for r in val}
    for r in records:
        assert r['label'] == 0 and r['label_source'] == 'competition_train_normal_only_rule'
        assert len(r['views']) == 5
        for v, rel in enumerate(r['views']):
            p = (ROOT/rel).resolve()
            assert p.is_relative_to((ROOT/'data/train_raw').resolve()) and p.name == f'{v}.png' and p.is_file()
    dataset = NormalViewDataset(manifest, root=ROOT)
    batch = 16; epochs = 200; per_epoch = len(dataset)//batch; planned = epochs*per_epoch
    config = dict(candidate_id='A02_INP_full_200ep', model='INP-Former DINOv2 ViT-B/14 reg4',
                  manifest=str(manifest), training_groups=900,
                  view_count=len(dataset), epochs=epochs, batch_size=batch, drop_last=True,
                  steps_per_epoch=per_epoch, planned_steps=planned, seed=532482,
                  lr=1e-3, final_lr=1e-4, warmup_steps=100, size=448,
                  encoder_precision='float32, TF32 disabled', cache_storage='float32',
                  head_precision='bfloat16 autocast, float32 loss and parameters',
                  initial_weights='fresh head, official DINOv2 pretrained backbone',
                  train_data_only=True, test_data_used=False, selection='predetermined epoch 200; normal loss is not anomaly validation',
                  preprocessing='whole-image RGB bicubic 448 ImageNet normalization')
    write('config.json', config)
    source = RUN/'source'; source.mkdir()
    for name in ('competition_model.py', 'competition_data.py', 'train_a02_full.py'):
        shutil.copy2(Path(__file__).parent/name, source/name)
    write('status.json', dict(state='cache_equivalence_preflight', planned_steps=planned))
    model = build_model(BACKBONE).cuda()
    model.eval()
    images = torch.stack([dataset[i]['image'] for i in range(2)]).cuda()
    with torch.no_grad(): frozen = encode(model, images)
    full = model(images); cached = head(model, frozen)
    max_error = max(float((a-b).abs().max()) for a,b in zip(full[0]+full[1]+[full[2]], cached[0]+cached[1]+[cached[2]]))
    for a,b in zip(full[0]+full[1]+[full[2]], cached[0]+cached[1]+[cached[2]]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    lf = reconstruction_loss(*full); lc = reconstruction_loss(*cached)
    torch.testing.assert_close(lf, lc, rtol=1e-5, atol=1e-6)
    named = dict(model.named_parameters())
    names = ['prototype_token', 'bottleneck.0.fc1.weight', 'decoder.0.mlp.fc1.weight']
    model.zero_grad(set_to_none=True); lf.backward()
    gradients = {n: named[n].grad.clone() for n in names}
    model.zero_grad(set_to_none=True); lc.backward()
    for n in names: torch.testing.assert_close(gradients[n], named[n].grad, rtol=1e-4, atol=1e-6)
    write('cache_equivalence.json', dict(passed=True, forward_max_abs_error=max_error,
          loss_equivalence=True, sampled_gradient_equivalence=True, parameters=names,
          encoder_and_comparison_precision='float32'))
    model.zero_grad(set_to_none=True)
    del full, cached, lf, lc, gradients, images, frozen
    gc.collect(); torch.cuda.empty_cache()
    cache_bytes = len(dataset)*3*1024*768*4
    current = int(Path('/sys/fs/cgroup/memory.current').read_text())
    limit_text = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    if limit_text == 'max':
        available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        limit = current + available
    else:
        limit = int(limit_text)
    assert current+cache_bytes+12*1024**3 < limit
    cache = torch.empty((len(dataset), 3, 1024, 768), dtype=torch.float32)
    loader = DataLoader(dataset, batch_size=32, num_workers=10, shuffle=False, pin_memory=True, prefetch_factor=2)
    offset = 0; cache_start = time.time()
    with torch.no_grad():
        for data in loader:
            encoded = encode(model, data['image'].cuda(non_blocking=True))
            assert encoded.dtype == torch.float32 and torch.isfinite(encoded).all()
            count = len(encoded); cache[offset:offset+count].copy_(encoded.cpu()); offset += count
            if offset%320 == 0 or offset == len(dataset):
                write('status.json', dict(state='caching_fp32_features', images=offset, total_images=len(dataset)))
    assert offset == len(dataset)
    del loader, data, encoded
    gc.collect(); torch.cuda.empty_cache()
    cache_seconds = time.time()-cache_start
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = StableAdamW(params, lr=1e-3, betas=(.9,.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    generator = torch.Generator().manual_seed(532482)
    transfer = torch.empty((batch, 3, 1024, 768), dtype=torch.float32, pin_memory=True)
    step = 0; epoch_times = []; train_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(epochs):
        model.train(); model.encoder.eval()
        order = torch.randperm(len(dataset), generator=generator)
        total_loss = 0.; tick = time.time()
        for begin in range(0, per_epoch*batch, batch):
            torch.index_select(cache, 0, order[begin:begin+batch], out=transfer)
            x = transfer.cuda(non_blocking=True)
            lr = 1e-3*(step+1)/100 if step < 100 else 1e-4+9e-4*.5*(1+math.cos(math.pi*(step-100)/(planned-101)))
            for group in optimizer.param_groups: group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16): en, de, gather = head(model, x)
            loss = reconstruction_loss(en, de, gather)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, .1, error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.item()); total_loss += value; step += 1
            if step%100 == 0:
                write('status.json', dict(state='training', epoch=epoch+1, epochs=epochs, step=step,
                      planned_steps=planned, loss=value, lr=lr, elapsed_seconds=time.time()-start,
                      train_seconds=time.time()-train_start, estimated_remaining_seconds=(time.time()-train_start)/step*(planned-step)))
        duration = time.time()-tick; epoch_times.append(duration)
        stats = dict(epoch=epoch+1, step=step, mean_loss=total_loss/per_epoch, lr=lr,
                     epoch_seconds=duration, grad_norm_before_clip=float(grad))
        with (RUN/'epochs.jsonl').open('a') as f: f.write(json.dumps(stats)+'\n')
        print(json.dumps(stats), flush=True)
        if (epoch+1)%10 == 0: save_checkpoint(model, optimizer, generator, config, epoch, step)
    assert step == planned
    model.eval()
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    report = dict(state='complete', epochs=epochs, steps=step, planned_steps=planned,
                  batch_size=batch, training_groups=900, cache_gib=cache_bytes/1024**3,
                  cache_build_seconds=cache_seconds, training_seconds=time.time()-train_start,
                  total_seconds=time.time()-start, mean_epoch_seconds=float(np.mean(epoch_times)),
                  last_epoch_loss=stats['mean_loss'], finite_weights=True, test_data_used=False,
                  quality_evaluation=False, checkpoint=str(RUN/'model_epoch_200.pt'),
                  peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
    write('report.json', report); write('status.json', report)
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory; must not already exist')
    parser.add_argument('--backbone', type=Path, default=PACKAGE/'weights/dinov2_vitb14_reg4_pretrain.pth')
    args = parser.parse_args()
    ROOT, RUN, BACKBONE = args.data_root.resolve(), args.output.resolve(), args.backbone.resolve()
    if RUN.exists():
        raise FileExistsError('Use a fresh output directory; existing runs are immutable')
    try: main()
    except Exception as e:
        if RUN.exists(): write('status.json', dict(state='failed', error=repr(e)))
        raise
