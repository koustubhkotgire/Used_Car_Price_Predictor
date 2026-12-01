"""
chatbot.py
----------
LangChain + Groq conversational chatbot that:
  1. Collects 5 car details from the user one-by-one
  2. Validates each answer against the real dataset values
  3. Calls predict_price() when all 5 are collected
  4. Returns a formatted prediction message
"""

import os
import re
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from model import predict_price, format_price, COMPANIES, FUEL_TYPES, YEAR_MIN, YEAR_MAX

load_dotenv()

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_TEMPLATE = """You are CarBot, a friendly AI assistant that helps users
estimate the resale value of their used car in the Indian market.

Your ONLY job is to collect these 5 details one at a time, then trigger a prediction:
  1. car_name    - Full car model name (e.g. Maruti Suzuki Swift, Hyundai i20)
  2. company     - Brand name. Must be one of: {companies}
  3. year        - Year of purchase. Must be between {year_min} and {year_max}.
  4. kms_driven  - Total kilometres driven. A positive number.
  5. fuel_type   - Must be one of: {fuels}

RULES:
- Greet the user warmly on the first message.
- Ask for ONLY ONE detail per reply.
- If the user gives an invalid value, tell them what went wrong and ask again politely.
- Once you have all 5 valid details, output EXACTLY this line and nothing else:
  PREDICT|<car_name>|<company>|<year>|<kms_driven>|<fuel_type>
- Do NOT add any other text on the PREDICT line.
- After a prediction is shown, offer to predict another car.
- Keep replies SHORT and conversational (1-3 sentences max)."""

PREDICT_RE = re.compile(
    r"PREDICT\|(.+?)\|(.+?)\|(\d{4})\|(\d+)\|(.+)", re.IGNORECASE
)

# Build system message with actual dataset values
SYSTEM_MSG = SYSTEM_TEMPLATE.format(
    companies=", ".join(COMPANIES),
    year_min=YEAR_MIN,
    year_max=YEAR_MAX,
    fuels=", ".join(FUEL_TYPES),
)


# ── Chain factory ─────────────────────────────────────────────────────────────
def make_chain() -> dict:
    """Create a fresh Groq LLM and return with empty history."""
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )
    return {"llm": llm, "history": []}


# ── Main chat function ────────────────────────────────────────────────────────
def chat(chain: dict, user_input: str) -> str:
    """
    Send user_input to Groq and return the assistant reply.
    Intercepts PREDICT|... signals and calls the ML model.
    """
    llm = chain["llm"]

    # Build full message list
    lc_messages = [SystemMessage(content=SYSTEM_MSG)]

    # Add conversation history
    for h in chain["history"]:
        if h["role"] == "user":
            lc_messages.append(HumanMessage(content=h["content"]))
        elif h["role"] == "assistant":
            lc_messages.append(AIMessage(content=h["content"]))

    # Add current user message
    lc_messages.append(HumanMessage(content=user_input))

    # Call Groq
    raw = llm.invoke(lc_messages).content.strip()

    # Check every line for PREDICT signal
    for line in raw.splitlines():
        m = PREDICT_RE.match(line.strip())
        if m:
            car_name = m.group(1).strip()
            company  = m.group(2).strip()
            year     = int(m.group(3))
            kms      = int(m.group(4))
            fuel     = m.group(5).strip()

            try:
                price = predict_price(car_name, company, year, kms, fuel)
                low   = int(price * 0.90)
                high  = int(price * 1.10)

                result = (
                    f"🎉 **Prediction ready!**\n\n"
                    f"| Detail | Value |\n"
                    f"|---|---|\n"
                    f"| 🚗 Car | {car_name} |\n"
                    f"| 🏷️ Brand | {company} |\n"
                    f"| 📅 Year | {year} |\n"
                    f"| 🛣️ KMs Driven | {kms:,} km |\n"
                    f"| ⛽ Fuel | {fuel} |\n\n"
                    f"### Estimated Resale Value\n"
                    f"# {format_price(price)}\n\n"
                    f"**Price Range:** {format_price(low)} – {format_price(high)}\n\n"
                    f"---\n"
                    f"Would you like to estimate another car? 🚙"
                )

                # Save to history
                chain["history"].append({"role": "user",      "content": user_input})
                chain["history"].append({"role": "assistant", "content": result})
                return result

            except Exception as e:
                err = (
                    f"⚠️ Sorry, I couldn't calculate the price ({e}). "
                    f"Let's try again — what is the car name?"
                )
                chain["history"].append({"role": "user",      "content": user_input})
                chain["history"].append({"role": "assistant", "content": err})
                return err

    # Normal reply — save to history
    chain["history"].append({"role": "user",      "content": user_input})
    chain["history"].append({"role": "assistant", "content": raw})
    return raw