BASE = '/root/autodl-tmp/rankup_project/ssr_compare/'
import io

def patch(path, old, new, add_arg_after):
    p = BASE + path
    s = open(p, encoding='utf-8').read()
    if new.split('\n')[0].strip() in s and 'save_base' in s:
        print(path, 'ALREADY'); return
    assert old in s, (path, 'OLD_NOT_FOUND')
    s = s.replace(old, new, 1)
    if '--save-base' not in s:
        assert add_arg_after in s, (path, 'ARG_ANCHOR_NOT_FOUND')
        s = s.replace(add_arg_after, add_arg_after + "\n    ap.add_argument('--save-base', type=int, default=1)", 1)
    open(p, 'w', encoding='utf-8').write(s)
    print(path, 'PATCHED')

# rankup / rcus
for fn in ['src/matched/train_rankuprda_uvr.py', 'src/matched/train_rcus_uvr.py']:
    patch(fn,
          "    torch.save({'model': model.state_dict(), 'steps': a.steps}, out / 'base.pth')",
          "    if a.save_base:\n        torch.save({'model': model.state_dict(), 'steps': a.steps}, out / 'base.pth')",
          "ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))")

# mean teacher
patch('src/matched/train_mean_teacher.py',
      "    torch.save({'model': model.state_dict(), 'steps': a.steps, 'ema_decay': a.ema_decay}, out / 'base.pth')\n    torch.save({'model': teacher.state_dict(), 'steps': a.steps, 'ema_decay': a.ema_decay}, out / 'teacher.pth')",
      "    if a.save_base:\n        torch.save({'model': model.state_dict(), 'steps': a.steps, 'ema_decay': a.ema_decay}, out / 'base.pth')\n        torch.save({'model': teacher.state_dict(), 'steps': a.steps, 'ema_decay': a.ema_decay}, out / 'teacher.pth')",
      "ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))")

# supervised-mlp (train_m1_clean)
patch('src/baselines/train_m1_clean.py',
      "    torch.save({'model': model.state_dict(), 'steps': a.steps, 'arm': a.arm,\n                'seed': a.seed, 'fold': a.fold, 'lambda_u': a.lambda_u}, out/'base.pth')",
      "    if getattr(a, 'save_base', 1):\n        torch.save({'model': model.state_dict(), 'steps': a.steps, 'arm': a.arm,\n                    'seed': a.seed, 'fold': a.fold, 'lambda_u': a.lambda_u}, out/'base.pth')",
      "ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))")
print('done')
