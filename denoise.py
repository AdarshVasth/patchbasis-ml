"""Learn a clean-patch PCA subspace, then reconstruct noisy grayscale scenes."""
from dataclasses import dataclass
from io import BytesIO
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

SIZE=64
PATCH=8
TRAIN_SEEDS=tuple(range(32))
TEST_SEEDS=tuple(range(1000,1008))


def image_array(image):
    x=np.asarray(image,dtype=float)
    if x.shape!=(SIZE,SIZE) or not np.isfinite(x).all() or ((x<0)|(x>1)).any():
        raise ValueError('Use a finite 64×64 grayscale array in [0,1]')
    return x


def scene(seed):
    if not isinstance(seed,int) or not 0<=seed<=100000:raise ValueError('Use an integer seed from 0 to 100000')
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[0:SIZE,0:SIZE]/(SIZE-1)
    result=.1+.2*x+.1*y+.08*np.sin(2*np.pi*(x+rng.uniform()))
    for _ in range(4):
        left,top=rng.uniform(.05,.7,2);width,height=rng.uniform(.1,.35,2)
        mask=(x>=left)&(x<=left+width)&(y>=top)&(y<=top+height)
        result[mask]=rng.uniform(.15,.95)
    for _ in range(2):
        cx,cy=rng.uniform(.15,.85,2);radius=rng.uniform(.07,.2)
        result[(x-cx)**2+(y-cy)**2<=radius**2]=rng.uniform(.1,.9)
    return np.clip(result,0,1)


def patches(image):
    x=image_array(image)
    return x.reshape(8,PATCH,8,PATCH).transpose(0,2,1,3).reshape(64,64)


def assemble(blocks):
    blocks=np.asarray(blocks,dtype=float)
    if blocks.shape!=(64,64) or not np.isfinite(blocks).all():raise ValueError('Expected 64 flattened 8×8 patches')
    return blocks.reshape(8,8,PATCH,PATCH).transpose(0,2,1,3).reshape(SIZE,SIZE)


def noisy(image,sigma=.12,seed=50000):
    x=image_array(image)
    if not np.isfinite(sigma) or not .01<=sigma<=.3:raise ValueError('Noise sigma must be 0.01–0.30')
    return np.clip(x+np.random.default_rng(seed).normal(0,sigma,x.shape),0,1)


@dataclass
class PatchModel:
    pca: PCA

    def restore(self,image,components=12):
        if components not in (4,12,24,64):raise ValueError('Choose 4, 12, 24 or 64 components')
        blocks=patches(image)
        basis=self.pca.components_[:components]
        restored=(blocks-self.pca.mean_)@basis.T@basis+self.pca.mean_
        return np.clip(assemble(restored),0,1)


def fit(clean_images):
    if not 2<=len(clean_images)<=40:raise ValueError('Use 2–40 clean training scenes')
    training=np.concatenate([patches(image) for image in clean_images])
    return PatchModel(PCA(n_components=64,svd_solver='full',whiten=False).fit(training))


def train_default():return fit([scene(seed) for seed in TRAIN_SEEDS])


def metrics(clean,predicted):
    clean=image_array(clean);predicted=image_array(predicted)
    mse=float(np.mean((clean-predicted)**2))
    return {'mse':mse,'psnr_db':float(-10*np.log10(max(mse,1e-12)))}


def compare(model,seed=1000,sigma=.12,components=12):
    clean=scene(seed);observed=noisy(clean,sigma,seed+50000)
    restored=model.restore(observed,components)
    blurred=gaussian_filter(observed,sigma=.7,mode='reflect')
    images={'clean':clean,'noisy':observed,'pca':restored,'blur':blurred}
    report=pd.DataFrame([{'method':name,**metrics(clean,images[name])} for name in ['noisy','pca','blur']])
    return images,report


def evaluate(model):
    rows=[]
    for seed in TEST_SEEDS:
        _,report=compare(model,seed,.12,12)
        rows.extend({'seed':seed,**row} for row in report.to_dict('records'))
    audit=pd.DataFrame(rows)
    summary=audit.groupby('method',sort=False)[['mse','psnr_db']].mean().reset_index()
    return summary,audit


def png_bytes(image):
    pixels=np.rint(image_array(image)*255).astype(np.uint8)
    output=BytesIO();Image.fromarray(pixels).save(output,format='PNG')
    return output.getvalue()
