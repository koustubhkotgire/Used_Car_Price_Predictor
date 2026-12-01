"""
app.py
------
Streamlit chat interface for the AI Car Price Predictor ChatBot.
Run with:  streamlit run app.py
"""

import streamlit as st
from chatbot import make_chain, chat
from model import COMPANIES, FUEL_TYPES, YEAR_MIN, YEAR_MAX, predict_price, format_price

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        margin-bottom: 1.5rem;
        font-size: 1rem;
    }
    .stChatMessage { border-radius: 12px; }
    .metric-box {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 4px 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────────────────────
if "chain" not in st.session_state:
    st.session_state.chain = make_chain()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Hi! I'm **CarBot**, your AI car price estimator.\n\n"
                "Tell me about your car and I'll predict its resale value "
                "in seconds. Let's start — **what is the name of your car?** "
                "(e.g. Maruti Suzuki Swift, Hyundai i20)"
            ),
        }
    ]

if "prediction_count" not in st.session_state:
    st.session_state.prediction_count = 0


# ── Layout ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🚗 AI Car Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by Machine Learning · Indian  Car Market</div>', unsafe_allow_html=True)

# Two columns: chat (left) | sidebar info (right)
col_chat, col_info = st.columns([2, 1], gap="large")

# ────────────────────────────────────────────────────────────────────────────
# LEFT COLUMN — Chat
# ────────────────────────────────────────────────────────────────────────────
with col_chat:
    # Chat history
    chat_container = st.container(height=480)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "🧑"):
                st.markdown(msg["content"])

    # Input box
    user_input = st.chat_input("Type your message here…")

    if user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Get bot response
        with st.spinner("CarBot is thinking…"):
            response = chat(st.session_state.chain, user_input)

        # Track predictions
        if "Estimated Resale Value" in response:
            st.session_state.prediction_count += 1

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

# ────────────────────────────────────────────────────────────────────────────
# RIGHT COLUMN — Info & Quick Predict
# ────────────────────────────────────────────────────────────────────────────
with col_info:

    # ── Quick Predict Form ──────────────────────────────────────────────────
    st.subheader("⚡ Quick Predict")
    st.caption("Fill the form for an instant price — no chat needed.")

    with st.form("quick_predict_form"):
        car_name  = st.text_input("Car Name", placeholder="e.g. Maruti Suzuki Swift")
        company   = st.selectbox("Company / Brand", COMPANIES)
        year      = st.slider("Year of Purchase", YEAR_MIN, YEAR_MAX, 2015)
        kms       = st.number_input("Kilometres Driven", min_value=0, max_value=400000,
                                    value=30000, step=1000)
        fuel      = st.selectbox("Fuel Type", FUEL_TYPES)
        submitted = st.form_submit_button("🔮 Predict Price", use_container_width=True)

    if submitted:
        if not car_name.strip():
            st.error("Please enter the car name.")
        else:
            with st.spinner("Calculating…"):
                try:
                    price = predict_price(car_name.strip(), company, year, int(kms), fuel)
                    low   = int(price * 0.90)
                    high  = int(price * 1.10)
                    st.success(f"### {format_price(price)}")
                    st.caption(f"Range: {format_price(low)} – {format_price(high)}")
                    st.session_state.prediction_count += 1
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    st.divider()

    # ── Stats ──────────────────────────────────────────────────────────────
    st.subheader("📊 Dataset Info")
    c1, c2 = st.columns(2)
    c1.metric("Total Records", "816")
    c2.metric("Predictions Made", st.session_state.prediction_count)

    st.subheader("🏷️ Supported Brands")
    brand_html = " ".join(
        f'<span style="background:#e8eaf6;border-radius:6px;'
        f'padding:2px 8px;margin:2px;display:inline-block;'
        f'font-size:0.78rem;">{b}</span>'
        for b in COMPANIES
    )
    st.markdown(brand_html, unsafe_allow_html=True)

    st.subheader("⛽ Fuel Types")
    st.markdown(", ".join(f"**{f}**" for f in FUEL_TYPES))

    st.subheader("📅 Year Range")
    st.markdown(f"**{YEAR_MIN}** – **{YEAR_MAX}**")

    st.divider()

    # ── Reset ──────────────────────────────────────────────────────────────
    if st.button("🔄 Reset Conversation", use_container_width=True):
        st.session_state.chain = make_chain()
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "✅ Fresh start! I'm ready to help you again.\n\n"
                    "**What car would you like to value?**"
                ),
            }
        ]
        st.rerun()