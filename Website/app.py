from flask import Flask, render_template, request
import pickle
import numpy as np

def prediction(list):
   filename = 'model/predictor.pickle'
   with open(filename, 'rb') as file:
       model = pickle.load(file)
   pred_value = model.predict([list])
   return pred_value

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    pred = 0
    if request.method == "POST":
        ram = request.form.get("ram")
        weight = request.form.get("weight")
        company = request.form.get("company")
        touchscreen = request.form.get("touchscreen")
        ips = request.form.get("ips")
        typename = request.form.get("typename")
        opsys = request.form.get("opsys")
        cpuname = request.form.get("cpuname")
        gpuname = request.form.get("gpuname")

        feature_list = []
        feature_list.append(int(ram))
        feature_list.append(float(weight))
        feature_list.append(1 if touchscreen else 0)
        feature_list.append(1 if ips else 0)

        company_list = ["Acer", "Asus", "Dell", "HP", "Lenovo", "MSI", "Toshiba", "Apple", "Other"]
        typename_list = ["2in1convertible", "Notebook", "Gaming", "Ultrabook", "Netbook", "Workstation"]
        opsys_list = ["windows", "mac", "linux", "other"]
        cpuname_list = ["intelcorei3", "intelcorei5", "intelcorei7", "amd", "other"]
        gpuname_list = ["intel", "amd", "nvidia"]

        def traverse_list(lst, value):
            for item in lst:
                if item == value:
                    feature_list.append(1)
                else:
                    feature_list.append(0)
        
        traverse_list(company_list, company)
        traverse_list(typename_list, typename)
        traverse_list(opsys_list, opsys)
        traverse_list(cpuname_list, cpuname)
        traverse_list(gpuname_list, gpuname)

        pred = prediction(feature_list)*354
        pred = np.round(pred[0])

    return render_template('index.html', pred = pred)



if __name__ == "__main__":
    app.run(debug=True) 