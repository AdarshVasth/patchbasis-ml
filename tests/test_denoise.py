from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from sklearn.decomposition import PCA
from denoise import scene,patches,assemble,noisy,fit,train_default,metrics,compare,evaluate,png_bytes,image_array,TRAIN_SEEDS,TEST_SEEDS

@pytest.fixture(scope='module')
def model():return train_default()


def test_patch_coordinates_and_exact_roundtrip():
    image=np.arange(4096).reshape(64,64)/4095
    blocks=patches(image)
    np.testing.assert_array_equal(blocks[0],image[:8,:8].ravel())
    np.testing.assert_array_equal(blocks[1],image[:8,8:16].ravel())
    np.testing.assert_array_equal(blocks[8],image[8:16,:8].ravel())
    np.testing.assert_array_equal(assemble(blocks),image)


def test_training_boundary_only_clean_train_patches(monkeypatch):
    calls=[];original=PCA.fit
    def spy(self,x,*args,**kwargs):
        calls.append(np.array(x).copy());return original(self,x,*args,**kwargs)
    monkeypatch.setattr(PCA,'fit',spy)
    m=train_default()
    expected=np.concatenate([patches(scene(s)) for s in TRAIN_SEEDS])
    np.testing.assert_array_equal(calls[0],expected)
    assert calls[0].shape==(2048,64) and set(TRAIN_SEEDS).isdisjoint(TEST_SEEDS)
    compare(m);evaluate(m);assert len(calls)==1


def test_actual_basis_orthogonality_and_full_rank_identity(model):
    basis=model.pca.components_
    np.testing.assert_allclose(basis@basis.T,np.eye(64),atol=1e-12)
    assert model.pca.n_samples_==2048
    image=noisy(scene(1000),.12,51000)
    np.testing.assert_allclose(model.restore(image,64),image,atol=1e-12)
    assert np.linalg.norm(model.restore(image,4)-image)>.1
    scores=model.pca.transform(patches(image));scores[:,12:]=0
    reference=np.clip(assemble(model.pca.inverse_transform(scores)),0,1)
    np.testing.assert_allclose(model.restore(image,12),reference,atol=1e-12)


def test_determinism_and_noise_clipping():
    a=scene(1000)
    np.testing.assert_array_equal(a,scene(1000))
    x=noisy(a,.3,8);np.testing.assert_array_equal(x,noisy(a,.3,8))
    assert x.min()>=0 and x.max()<=1 and not np.array_equal(x,a)
    with pytest.raises(ValueError):noisy(a,0)


def test_metrics_and_evaluation(model):
    assert metrics(np.zeros((64,64)),np.full((64,64),.5))['mse']==.25
    assert metrics(np.zeros((64,64)),np.full((64,64),.5))['psnr_db']==pytest.approx(6.020599913)
    assert metrics(scene(1000),scene(1000))['psnr_db']==120
    summary,audit=evaluate(model)
    assert len(audit)==24 and len(summary)==3 and set(audit.seed)==set(TEST_SEEDS)
    for row in summary.to_dict('records'):
        assert row['mse']==pytest.approx(audit[audit.method==row['method']].mse.mean())
    assert np.isfinite(audit[['mse','psnr_db']]).all().all()
    # Fixed simulated family only: no universal denoising guarantee.
    mean=summary.set_index('method').mse
    assert mean['pca']<mean['noisy']


def test_png_encoding_and_input_unchanged(model):
    image=noisy(scene(1000),.12,51000);before=image.copy()
    model.restore(image)
    np.testing.assert_array_equal(image,before)
    encoded=png_bytes(image)
    with Image.open(BytesIO(encoded)) as im:
        im.load();assert im.size==(64,64) and im.mode=='L'
        np.testing.assert_array_equal(np.asarray(im),np.rint(image*255).astype(np.uint8))


@pytest.mark.parametrize('bad',[np.zeros((8,8)),np.full((64,64),np.nan),np.full((64,64),1.1),np.zeros((64,64,3))])
def test_bad_images(bad):
    with pytest.raises(ValueError):image_array(bad)


def test_bad_fit_and_components(model):
    with pytest.raises(ValueError):fit([scene(0)])
    with pytest.raises(ValueError):model.restore(scene(1000),7)
