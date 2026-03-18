# test_webrtc.py  ← run this first to confirm WebRTC works
import streamlit as st
from streamlit_webrtc import webrtc_streamer, RTCConfiguration

st.title("WebRTC Camera Test")
st.write("If you see your webcam below, WebRTC is working ✅")

RTC_CONFIG = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

webrtc_streamer(
    key="test",
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={"video": True, "audio": False},
)