from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
with open("random_forest_zoo.pkl", "rb") as file:
    model = pickle.load(file)

# Accuracy dari training (ISI sesuai hasilmu)
model_accuracy = 0.97  # contoh, ganti sesuai akurasi kamu

# Class mapping
class_map = {
    1: "Mamalia",
    2: "Burung",
    3: "Reptil",
    4: "Ikan",
    5: "Amfibi",
    6: "Serangga",
    7: "Invertebrata"
}

# Feature list
features = [
    'hair','feathers','eggs','milk','airborne','aquatic','predator',
    'toothed','backbone','breathes','venomous','fins','legs','tail',
    'domestic','catsize'
]

@app.route("/", methods=["GET","POST"])
def index():
    prediction = None

    if request.method == "POST":
        data = []
        for f in features:
            data.append(int(request.form.get(f)))

        input_data = np.array(data).reshape(1, -1)
        pred = model.predict(input_data)[0]

        animal_class = class_map[pred]
        prediction = f"Hewan ini diprediksi termasuk: {animal_class} (class {pred})"

    return render_template(
        "index.html", 
        prediction=prediction, 
        features=features, 
        model_accuracy=model_accuracy
    )

if __name__ == "__main__":
    app.run(debug=True)
