from flask import Flask, render_template, request
from weather import get_current_weather
import joblib
import numpy as np


app = Flask(__name__)
model = joblib.load("weather_model.pkl")
@app.route('/')
@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/weather')
def get_weather():
    city = request.args.get('city')
    # Check for empty strings or string with only spaces
    if not bool(city.strip()):
        # You could render "City Not Found" instead like we do below
        city = "Mumbai"
    weather_data = get_current_weather(city)
   # City is not found by API
    if weather_data.get('cod') != 200:
        return render_template('notfound.html')

    return render_template(
        "weather.html",
        title=weather_data["name"],
        status=weather_data["weather"][0]["description"].capitalize(),
        temp=f"{weather_data['main']['temp']:.1f}",
        feels_like=f"{weather_data['main']['feels_like']:.1f}"
    )


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        city = request.form.get('city')
        day = int(request.form.get('day'))
        month = int(request.form.get('month'))
        year = int(request.form.get('year'))

        # Use current temperature as "yesterday" temperature
        weather_data = get_current_weather(city)
        if weather_data.get('cod') != 200:
            return render_template('notfound.html')
        temp_yesterday = weather_data['main']['temp']  # °C

        # Prepare features for model
        X = np.array([[day, month, year, temp_yesterday]])

        # Predict tomorrow's temperature
        prediction = model.predict(X)[0]

        return render_template('weather.html', title=city, prediction=round(prediction, 2))

    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)

