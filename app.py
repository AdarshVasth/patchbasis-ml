import streamlit as st
import pandas as pd
from denoise import train_default,compare,png_bytes,evaluate,TEST_SEEDS

st.set_page_config(page_title='PatchBasis ML',page_icon='▦',layout='wide')
st.title('PatchBasis ML')
st.caption('Learned patch reconstruction · PCA · original synthetic scenes · local CPU')
st.info('A PCA basis is fitted to 2,048 clean training patches. No test image or noise sample enters that fit. Denoising projects noisy 8×8 blocks onto a smaller learned subspace. A fixed Gaussian blur provides a simple nonlearned comparison.')

@st.cache_resource
def trained():return train_default()

model=trained()
seed=st.selectbox('Held-out scene seed',list(TEST_SEEDS))
components=st.selectbox('Retained components',[4,12,24,64],index=1)
sigma=st.slider('Added noise standard deviation',.01,.30,.12,.01)
images,report=compare(model,seed,sigma,components)
columns=st.columns(4)
for col,key,title in zip(columns,['clean','noisy','pca','blur'],['Clean reference','Noisy input','PCA reconstruction','Gaussian blur']):
    col.image(images[key],caption=title,width=192,clamp=True)
st.caption('All panels are 64×64 grayscale arrays shown enlarged. Clean reference is available only because this scene is simulated. The model receives only the noisy array during reconstruction.')
a,b,c=st.columns(3)
for col,name,title in zip([a,b,c],['noisy','pca','blur'],['Noisy PSNR','PCA PSNR','Blur PSNR']):
    col.metric(title,f'{report.loc[report.method==name,"psnr_db"].iloc[0]:.2f} dB')
st.dataframe(report)
st.download_button('Download reconstructed PNG',png_bytes(images['pca']),'patchbasis-reconstruction.png','image/png')
st.caption('PNG export rounds pixels to 8-bit values. Metrics use floating-point images before export. Higher PSNR means lower squared error here, not guaranteed perceptual quality or recovered truth.')
with st.expander('Learned variance and fixed benchmark'):
    cumulative=model.pca.explained_variance_ratio_.cumsum()
    st.line_chart(pd.DataFrame({'retained_training_variance':cumulative},index=range(1,65)))
    st.write(f'Current retained variance: {cumulative[components-1]:.2%}. This is training variance, not denoising accuracy.')
    summary,audit=evaluate(model)
    st.dataframe(summary)
    st.caption('Fixed benchmark: eight held-out scenes, sigma 0.12, 12 components; changing controls above does not change this table. Settings were fixed in advance.')
    st.download_button('Download benchmark audit',audit.to_csv(index=False),'patchbasis-benchmark.csv','text/csv')
with st.expander('Limits and learning notes'):
    st.write('Training seeds 0–31; test seeds 1000–1007. Patches do not overlap and no clean test target is used in restore(). Gaussian blur uses sigma=0.7 pixels, reflect boundaries. Both outputs are compared against the same clean image.')
    st.write('Fewer components discard both noise and some real detail. Keeping all 64 components reconstructs the noisy input, providing no denoising. Nonoverlapping patches can leave block boundaries. The training family is simple grayscale geometry, not natural photographs. There is no uploaded-photo processing, generative model, inpainting or super-resolution. No real-image quality or public deployment claim is made.')
