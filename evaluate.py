import json
from pathlib import Path
import numpy as np
from denoise import train_default,evaluate,compare,png_bytes

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    model=train_default();summary,audit=evaluate(model)
    audit.to_csv(out/'test_metrics.csv',index=False,float_format='%.10f')
    summary.to_csv(out/'summary.csv',index=False,float_format='%.10f')
    (out/'metrics.json').write_text(json.dumps({'train_scenes':32,'train_patches':2048,'test_scenes':8,'patch_size':8,'components':12,'noise_sigma':.12,'summary':summary.to_dict('records')},indent=2)+'\n')
    images,_=compare(model)
    np.savetxt(out/'sample_clean_scene.csv',images['clean'],delimiter=',',fmt='%.6f')
    # Generated PNG previews are reproducible local outputs, not required repository inputs.
    preview=out/'previews';preview.mkdir(exist_ok=True)
    for name,image in images.items():(preview/f'{name}.png').write_bytes(png_bytes(image))
    print(summary.to_string(index=False))
