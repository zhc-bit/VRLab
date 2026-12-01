import os,sys,pathlib,argparse,json,subprocess
ROOT=pathlib.Path(os.environ.get('VRLAB_ROOT',pathlib.Path(__file__).absolute().parents[1]))
SOURCE=ROOT/'source/BlockGaussian'
sys.path.insert(0,str(SOURCE));os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np,torch,yaml
from easydict import EasyDict

def check():
    from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    from simple_knn._C import distCUDA2
    from utils.graphics_utils import getProjectionMatrix
    device='cuda';points=torch.tensor([[0.,0.,2.],[.2,0.,2.],[0.,.2,2.],[-.2,0.,2.],[0.,0.,.05]],device=device)
    assert torch.isfinite(distCUDA2(points)).all()
    proj=getProjectionMatrix(.01,100.,1.,1.).T.contiguous().to(device)
    settings=GaussianRasterizationSettings(image_height=32,image_width=32,tanfovx=.5463,tanfovy=.5463,bg=torch.zeros(3,device=device),scale_modifier=1.,viewmatrix=torch.eye(4,device=device),projmatrix=proj,sh_degree=0,campos=torch.zeros(3,device=device),prefiltered=False,debug=False,antialiasing=False)
    renderer=GaussianRasterizer(settings)
    points.requires_grad_(True)
    image,radii,depth=renderer(means3D=points,means2D=torch.zeros_like(points,requires_grad=True),colors_precomp=torch.ones((5,3),device=device)*.3,shs=None,opacities=torch.ones((5,1),device=device)*.8,scales=torch.tensor([[.12]*3]*4+[[.004]*3],device=device),rotations=torch.tensor([[1.,0.,0.,0.]],device=device).repeat(5,1),cov3D_precomp=None)
    image.sum().backward();torch.cuda.synchronize()
    assert image.shape==(3,32,32) and torch.isfinite(image).all() and (radii>0).any() and radii[-1]>0 and torch.isfinite(points.grad).all()
    from scene.colmap_loader import read_extrinsics_binary,read_intrinsics_binary,read_points3D_binary_
    folder=ROOT/'data/matrixcity_fusion/sparse/0';views=read_extrinsics_binary(folder/'images.bin');pts=read_points3D_binary_(folder/'points3D.bin',scale=1.0)
    for view in views.values():assert (ROOT/'data/matrixcity_fusion/images'/view.name).exists()
    assert len(pts)>10000 and len(views)>40
    print('checks passed:',torch.cuda.get_device_name(),len(views),'views,',len(pts),'initial points',flush=True)

def partition(cfg,out):
    from scene_partition import scene_partion
    import scene_partition,matplotlib.pyplot as plt
    profile=json.loads((ROOT/'data/matrixcity_fusion/provenance.json').read_text())
    scene_partition.select_scene_area=lambda pts,cameras:np.array(profile['roi_xz'])
    plt.show=lambda:plt.close()
    scene_partion(cfg,vertical_axis=cfg.vertical_axis)
    info=json.loads((out/'blocks_info.json').read_text());assert info['num_blocks']>=2,'The required pipeline must train at least two real blocks.'
    print('partition passed:',info['num_blocks'],'blocks',flush=True)
    (out/'config.yaml').write_text(yaml.safe_dump(dict(cfg),sort_keys=False),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','partition','train','merge']);p.add_argument('--out',default='results/reconstruction');p.add_argument('--iterations',type=int);p.add_argument('--block',type=int)
    args=p.parse_args()
    if args.command=='check':check();sys.exit()
    out=pathlib.Path(args.out);out=out if out.is_absolute() else ROOT/out;out.mkdir(parents=True,exist_ok=True)
    cfg=EasyDict(yaml.safe_load((ROOT/'configs/buildings.yaml').read_text()))
    cfg.scene_dirpath=str(ROOT/'data/matrixcity_fusion');cfg.output_dirpath=str(out)
    if args.iterations:cfg.iterations=args.iterations
    if args.command=='partition':partition(cfg,out)
    else:
        config=out/'config.yaml'
        if args.command=='train':
            if not (out/'blocks_info.json').exists():partition(cfg,out)
            config.write_text(yaml.safe_dump(dict(cfg),sort_keys=False),encoding='utf-8')
            cmd=[sys.executable,str(SOURCE/'train.py'),'-c',str(config),'-s',cfg.scene_dirpath,'-o',str(out)]
            if args.block is not None:cmd.extend(['-b',str(args.block)])
        else:cmd=[sys.executable,str(SOURCE/'block_fusion.py'),'-o',str(out),'--merge']
        subprocess.run(cmd,cwd=SOURCE,check=True)
        if args.command=='train':
            from plyfile import PlyData
            info=json.loads((out/'blocks_info.json').read_text())
            bids=[args.block] if args.block is not None else range(info['num_blocks'])
            rows=[]
            for bid in bids:
                file=out/f'point_cloud/{bid}/point_cloud_{cfg.iterations}.ply'
                v=PlyData.read(file)['vertex'].data
                assert len(v)>0 and all(np.isfinite(v[n]).all() for n in v.dtype.names)
                rows.append({'block':bid,'iterations':cfg.iterations,'count':len(v),'file':file.relative_to(out).as_posix()})
            (out/'training_summary.json').write_text(json.dumps({'blocks':rows,'completed':True},indent=2),encoding='utf-8')
            print('Training completed:',len(rows),'blocks; each',cfg.iterations,'steps. Saved PLY files checked.',flush=True)
