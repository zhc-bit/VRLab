"""Supplied output validation. This does not implement Gaussian simplification."""
import json,pathlib,numpy as np,hashlib
from plyfile import PlyData

def within(base,value):
    p=pathlib.Path(value)
    if p.is_absolute() or '..' in p.parts:raise ValueError('LOD paths must stay within the output directory')
    target=(base/p).resolve();target.relative_to(base.resolve());return target

def validate(pack_path,source_path):
    pack_path=pathlib.Path(pack_path);source_path=pathlib.Path(source_path)
    pack=json.loads(pack_path.read_text(encoding='utf-8'));source=json.loads(source_path.read_text(encoding='utf-8'))
    assert pack['format']=='VRLAB_BLOCK_LOD_V1'
    near,far=map(float,pack['switch_distances']);h=float(pack['hysteresis'])
    assert np.isfinite([near,far,h]).all() and 0<near<far and 0<=h<(far-near)/2
    assert len(pack['blocks'])==len(source['blocks'])>=2
    sources={b['id']:b for b in source['blocks']};full=0;counts=[0,0,0];native=['SIBR_BLOCK_LOD_V1',str(len(pack['blocks'])),f'{near} {far} {h}'];paths=set()
    for b in pack['blocks']:
        s=sources.pop(b['id']);original=source_path.parent/s['ply'];v0=PlyData.read(original)['vertex'].data;full+=len(v0)
        assert np.allclose(b['bbox_min'],s['bbox_min']) and np.allclose(b['bbox_max'],s['bbox_max'])
        assert len(b['levels'])==3
        native.append(' '.join(map(str,b['bbox_min']+b['bbox_max'])))
        previous=len(v0)
        rowtype=np.dtype((np.void,v0.dtype.itemsize));previous_rows=np.sort(v0.view(rowtype).ravel())
        for i,level in enumerate(b['levels']):
            p=within(pack_path.parent,level['path']);assert p not in paths;paths.add(p)
            with p.open('rb') as header:
                assert header.readline().strip()==b'ply' and header.readline().strip()==b'format binary_little_endian 1.0' and header.readline().startswith(b'element vertex '),'Viewer requires the canonical PLY header without added comments'
            ply=PlyData.read(p);v=ply['vertex'].data
            assert not ply.text and ply.byte_order=='<' and v.dtype==v0.dtype,'Preserve binary PLY property order, names and data types'
            assert 0<len(v)<=previous and len(v)==level['count'];previous=len(v)
            assert all(np.isfinite(v[name]).all() for name in v.dtype.names)
            # All levels remain unchanged subsets; each simplified level is nested
            # in the preceding one. The finest level may also be simplified.
            sub=v.view(rowtype).ravel();ind=np.searchsorted(previous_rows,sub)
            assert (ind<len(previous_rows)).all() and (previous_rows[ind]==sub).all(),'Each level must be an unchanged subset of the preceding level'
            previous_rows=np.sort(sub)
            if i>0:assert len(v)<len(v0)
            counts[i]+=len(v);native.append(level['path'])
    native_path=pack_path.parent/'lod_native.txt';native_path.write_text('\n'.join(native)+'\n',encoding='ascii')
    result={'passed':True,'full_count':full,'level_counts':counts,'pack_bytes':sum(p.stat().st_size for p in paths),'levels':3,'switch_distances':[near,far]}
    (pack_path.parent/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('LOD checks passed:',counts,'total LOD files',round(result['pack_bytes']/1048576,2),'MiB')
    return result
