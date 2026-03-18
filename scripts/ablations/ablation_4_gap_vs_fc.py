#!/usr/bin/env python3
"""Ablation 4: GAP vs FC Style encoder."""
import os,sys
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0,ROOT)
os.chdir(ROOT)

def main():
    import argparse,numpy as np
    from comparison_methods.dataset import load_list
    from skimage.metrics import peak_signal_noise_ratio as psnr,structural_similarity as ssim
    from skimage.transform import resize
    from PIL import Image
    import torch
    from model import EnhanceNet
    from model_ablations import EnhanceNetGAPFC
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_root',default='DATA')
    ap.add_argument('--ours_ckpt',default='runs/exp_lol/best.pth')
    ap.add_argument('--gapfc_ckpt',default='runs/ablation_gapfc/best.pth')
    ap.add_argument('--out',default='results/ablation_4_gap_vs_fc.txt')
    ap.add_argument('--datasets',nargs='+',default=['lol','lolv2','velol','llvip_visible'])
    ap.add_argument('--n_refs',type=int,default=10)
    ap.add_argument('--ours_ckpt_llvip_visible',default='',help='llvip_visible 专用 ckpt')
    args=ap.parse_args()
    data_root=os.path.abspath(args.data_root)
    out_path=os.path.join(ROOT,args.out)
    os.makedirs(os.path.dirname(out_path) or '.',exist_ok=True)
    def _cfg(ds):
        if ds=='lol': return os.path.join(data_root,'val.txt'),data_root
        if ds=='lolv2':
            p=os.path.join(data_root,'downloads','LOLv2')
            return os.path.join(p,'val_lolv2.txt'),p if os.path.isdir(p) else data_root
        if ds=='velol':
            p=os.path.join(data_root,'downloads','VE_LOL')
            return os.path.join(p,'val_velol.txt'),p if os.path.isdir(p) else data_root
        if ds=='llvip_visible':
            return os.path.join(data_root,'val_llvip_visible.txt'),data_root
        return None,data_root
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ours_ckpt=args.ours_ckpt if os.path.isabs(args.ours_ckpt) else os.path.join(ROOT,args.ours_ckpt)
    gapfc_ckpt=args.gapfc_ckpt if os.path.isabs(args.gapfc_ckpt) else os.path.join(ROOT,args.gapfc_ckpt)
    results=[]
    def _run(net,items,inds):
        psnr_l,ssim_l=[],[]
        for ri in inds[:5]:
            ref=items[ri][1]
            for j,(low,high) in enumerate(items):
                if j==ri: continue
                low_t=torch.from_numpy(low).float().permute(2,0,1).unsqueeze(0).to(device)
                ref_t=torch.from_numpy(ref).float().permute(2,0,1).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred=net(low_t,ref_t).clamp(-1,1)
                    res=(pred+1)/2
                    enh=(low_t+res).clamp(0,1)
                enh=reinhard_color_transfer(enh[0].cpu().numpy().transpose(1,2,0),ref)
                hu8,eu8=(high*255).astype(np.uint8),(np.clip(enh,0,1)*255).astype(np.uint8)
                psnr_l.append(psnr(hu8,eu8,data_range=255))
                ssim_l.append(ssim(hu8,eu8,channel_axis=2,data_range=255))
        return np.mean(psnr_l) if psnr_l else 0,np.mean(ssim_l) if ssim_l else 0
    for ds in args.datasets:
        lp,dr=_cfg(ds)
        if not lp or not os.path.isfile(lp): continue
        pairs=load_list(lp,dr)
        if not pairs: continue
        items=[]
        for i in range(min(50,len(pairs))):
            lpath,hpath=pairs[i][0],pairs[i][1]
            if os.path.isfile(lpath) and os.path.isfile(hpath):
                low=np.array(Image.open(lpath).convert('RGB'),dtype=np.float64)/255.0
                high=np.array(Image.open(hpath).convert('RGB'),dtype=np.float64)/255.0
                if low.shape[0]!=256: low=resize(low,(256,256),order=1,anti_aliasing=True); high=resize(high,(256,256),order=1,anti_aliasing=True)
                items.append((low,high))
        if len(items)<2: continue
        inds=list(np.linspace(0,len(items)-1,min(args.n_refs,len(items)),dtype=int))
        pg,sg=0,0
        oc=args.ours_ckpt_llvip_visible if ds=='llvip_visible' and args.ours_ckpt_llvip_visible else args.ours_ckpt
        oc=os.path.join(ROOT,oc) if not os.path.isabs(oc) else oc
        if os.path.isfile(oc):
            n=EnhanceNet().to(device); n.load_state_dict(torch.load(oc,map_location='cpu')); n.eval()
            pg,sg=_run(n,items,inds)
        pf,sf=0,0
        if os.path.isfile(gapfc_ckpt):
            n=EnhanceNetGAPFC().to(device); n.load_state_dict(torch.load(gapfc_ckpt,map_location='cpu')); n.eval()
            pf,sf=_run(n,items,inds)
        results.append((ds,pg,sg,pf,sf))
        print(f'{ds}: GAP PSNR={pg:.2f} | FC PSNR={pf:.2f}')
    with open(out_path,'w') as f:
        f.write('Ablation 4: GAP vs FC\n')
        for r in results: f.write(f'{r[0]}: GAP={r[1]:.2f} FC={r[3]:.2f}\n')
    print(f'Saved: {out_path}')

if __name__=='__main__':
    main()
