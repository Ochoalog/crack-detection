import streamlit as st
from inference import predict_image, resolve_model_path

MODEL_PATH = resolve_model_path()

st.title("Detector de Trincas e Fissuras")
st.caption(f"Modelo carregado: {MODEL_PATH}")

confidence = st.slider(
    "Limiar de confianca",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

uploaded_file = st.file_uploader(
    "Selecione uma imagem",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.read()

    st.subheader("Imagem enviada")
    st.image(uploaded_bytes)

    prediction = predict_image(
        image_bytes=uploaded_bytes,
        confidence=confidence,
        include_annotated_base64=False
    )

    st.subheader("Resultado")

    st.image(
        prediction["annotated_image"],
        caption=f"Fissuras encontradas: {prediction['crack_count']}"
    )

    st.metric(
        "Quantidade de fissuras",
        prediction["crack_count"]
    )

    if prediction["detections"]:
        st.subheader("Deteccoes")
        st.dataframe(prediction["detections"], use_container_width=True)
    else:
        st.info("Nenhuma fissura foi detectada com o limiar selecionado.")