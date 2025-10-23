from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model and columns
model = pickle.load(open("model.pkl","rb"))
feature_columns = pickle.load(open("feature_columns.pkl","rb"))

# Extract all locality names from feature columns
localities = [col.replace('locality_','') for col in feature_columns if col.startswith('locality_')]

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = None
    prediction_value = None
    low_price = None
    high_price = None

    # Retain form input
    area = ''
    bedrooms = ''
    bathrooms = ''
    locality = localities[0] if localities else ''

    if request.method == 'POST':
        try:
            area = request.form['area']
            bedrooms = request.form['bedrooms']
            bathrooms = request.form['bathrooms']
            locality = request.form['locality'].strip()

            df = pd.DataFrame([[float(area), float(bedrooms), float(bathrooms), locality]],
                              columns=['area','bedrooms','bathrooms','locality'])
            df = pd.get_dummies(df, columns=['locality'])

            # Add missing columns
            for col in feature_columns:
                if col not in df.columns:
                    df[col] = 0

            df = df[feature_columns]

            # Predict
            prediction_value = model.predict(df)[0]
            low_price = prediction_value * 0.8
            high_price = prediction_value * 1.2
            prediction_text = f"🏡 Predicted House Price: ₹{prediction_value:,.2f}"

        except Exception as e:
            prediction_text = f"❌ Error: {e}"

    return render_template('index.html',
                           prediction_text=prediction_text,
                           prediction_value=prediction_value,
                           low_price=low_price,
                           high_price=high_price,
                           area=area,
                           bedrooms=bedrooms,
                           bathrooms=bathrooms,
                           locality=locality,
                           localities=localities)

if __name__ == "__main__":
    app.run(debug=True)
