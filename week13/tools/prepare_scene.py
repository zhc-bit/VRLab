"""Save merged BlockGaussian output as a portable scene and per-block AI input."""
import argparse,json,os,pathlib,shutil,numpy as np
from plyfile import PlyData
ROOT=pathlib.Path(os.environ.get('LAB_ROOT',pathlib.Path(__file__).absolute().parents[1]))
def prepare(model):
    source=ROOT/'source/BlockGaussian';import sys;sys.path.insert(0,str(source))
    from scene.colmap_loader import read_extrinsics_binary,read_intrinsics_binary,qvec2rotmat
    model=pathlib.Path(model)
    info=json.loads((model/'blocks_info.json').read_text());blocks=[];count=0
    for bid in range(info['num_blocks']):
        p=model/f'point_cloud_postfix/point_cloud_{bid}.ply';v=PlyData.read(p)['vertex'].data
        xyz=np.column_stack([v[n] for n in ['x','y','z']]);count+=len(v)
        assert len(v)>10 and np.isfinite(xyz).all()
        blocks.append({'id':bid,'ply':p.relative_to(model).as_posix(),'count':len(v),'bbox_min':xyz.min(0).tolist(),'bbox_max':xyz.max(0).tolist()})
    (model/'block_manifest.json').write_text(json.dumps({'format':'VRLAB_BLOCKS_V1','total_gaussians':count,'blocks':blocks},indent=2),encoding='utf-8')
    import yaml
    iterations=int(yaml.safe_load((model/'config.yaml').read_text(encoding='utf-8'))['iterations'])
    target=model/f'point_cloud/iteration_{iterations}';target.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(model/'point_cloud_merged.ply',target/'point_cloud.ply')
    shutil.copyfile(ROOT/'data/matrixcity_fusion/sparse/0/points3D.ply',model/'input.ply')
    cams=read_intrinsics_binary(ROOT/'data/matrixcity_fusion/sparse/0/cameras.bin');views=read_extrinsics_binary(ROOT/'data/matrixcity_fusion/sparse/0/images.bin')
    cameras=[]
    for i,v in enumerate(views.values()):
        w2c=np.eye(4);w2c[:3,:3]=qvec2rotmat(v.qvec);w2c[:3,3]=v.tvec;c2w=np.linalg.inv(w2c);intr=cams[v.camera_id]
        cameras.append({'id':i,'img_name':pathlib.Path(v.name).stem,'width':intr.width,'height':intr.height,'position':c2w[:3,3].tolist(),'rotation':c2w[:3,:3].tolist(),'fx':float(intr.params[0]),'fy':float(intr.params[1])})
    (model/'cameras_capture.json').write_text(json.dumps(cameras),encoding='utf-8')
    # Preserve the calibrated, level street viewing direction for desktop and PCVR.
    profile=json.loads((ROOT/'data/matrixcity_fusion/provenance.json').read_text())['default_view']
    position=np.array(profile['position']);up=np.array(profile['up']);forward=np.array(profile['forward']);back=-forward
    right=np.cross(forward,up);right/=np.linalg.norm(right);down=np.cross(forward,right)
    cameras[0]['position']=position.tolist();cameras[0]['rotation']=np.column_stack([right,down,forward]).tolist()
    (model/'cameras.json').write_text(json.dumps(cameras),encoding='utf-8')
    (model/'cfg_args').write_text("Namespace(sh_degree=3, white_background=False, source_path='.')",encoding='ascii')
    lines=['SIBR_VR_PLACEMENT_V1',' '.join(map(str,profile['centre'])),' '.join(map(str,up)),' '.join(map(str,back)),f"{profile['units_per_m']} {profile['distance_m']}"]
    (model/'scene_placement.txt').write_text('\n'.join(lines)+'\n',encoding='ascii')
    print('Merged scene saved:',count,'Gaussians,',round((model/'point_cloud_merged.ply').stat().st_size/1048576,2),'MiB; level front placement ready.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');a=p.parse_args();prepare(a.model)
