# 🚗 AI Car Price Predictor (CarBot)

A conversational AI app that estimates the **resale value of a used car in the Indian market**. Chat with **CarBot** (powered by Groq's Llama 3.3 70B via LangChain) or use the **Quick Predict** form. Predictions come from a Linear Regression model trained on Quikr car listings.

---

## ✨ Features

- 💬 **Chat interface**: CarBot asks for car details one at a time and validates each answer.
- ⚡ **Quick Predict form**: get an instant price without chatting.
- 📉 **Price range**: shows the estimate with a ±10% range.
- 🔁 **Auto-retrain**: if the saved `.pkl` doesn't match your scikit-learn version, the model retrains itself from the CSV.
- 🇮🇳 **Indian price format**: values shown in ₹ / Lakh.

## 🧠 How It Works

1. `chatbot.py` sends the conversation to Groq's LLM with a strict system prompt. It collects 5 details: **car name, company, year, kms driven, fuel type**.
2. When all 5 are valid, the LLM outputs a signal line: `PREDICT|name|company|year|kms|fuel`.
3. The app intercepts this line, calls `predict_price()` in `model.py`, and shows a formatted result.
4. `model.py` loads a scikit-learn pipeline (**OneHotEncoder + LinearRegression**) trained on the cleaned Quikr dataset.

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| UI | Streamlit |
| LLM | Groq (`llama-3.3-70b-versatile`) via LangChain |
| ML | scikit-learn, pandas, numpy |
| Data | Quikr used-car listings (cleaned, ~816 records) |

## 📁 Project Structure

```
.
├── app.py                      # Streamlit UI (chat + quick predict form)
├── chatbot.py                  # LangChain + Groq chatbot logic
├── model.py                    # Loads/retrains model, predict_price(), format_price()
├── retrain.py                  # Standalone script to retrain & save the model
├── Quikr_Analysis.ipynb        # Data cleaning, EDA and model building notebook
├── LinearRegressionModel.pkl   # Trained model pipeline
├── data/
│   ├── quikr_car.csv           # Raw scraped data
│   └── Cleaned_Car_data.csv    # Cleaned data used for training
├── requirements.txt
├── .env.example                # Template for your API key
├── .gitignore
└── README.md
```

> ⚠️ `model.py` and `retrain.py` read `data/Cleaned_Car_data.csv`. Make sure both CSVs are inside the `data/` folder.

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key
Get a free key at [console.groq.com](https://console.groq.com), then:
```bash
cp .env.example .env
# edit .env and set GROQ_API_KEY=your_key_here
```

### 5. (Optional) Retrain the model
```bash
python retrain.py
```

### 6. Run the app
```bash
streamlit run app.py
```

## 💡 Example Conversation

```
CarBot: What is the name of your car?
You:    Maruti Suzuki Swift
CarBot: Great! Which company/brand is it?
...
CarBot: Estimated Resale Value: ₹2,85,000  (Range: ₹2,56,500 – ₹3,13,500)
```

## ⚠️ Limitations

- Linear Regression on ~800 listings: estimates are **approximate**, not a professional valuation.
- Only brands, fuel types and years present in the dataset are supported (years roughly 1995–2019).
- The car model name must exist in the training data for best results.
- Chat flow depends on the LLM following the system prompt.

## 🔮 Future Improvements

- Try Random Forest / Gradient Boosting models
- Add more recent data and more features (owner count, transmission, city)
- Dropdown suggestions for car names
- Deploy on Streamlit Community Cloud

## 🔐 Security

Never commit your `.env` file or API keys. It is excluded via `.gitignore`.

## 📄 License

MIT: feel free to use and modify.
