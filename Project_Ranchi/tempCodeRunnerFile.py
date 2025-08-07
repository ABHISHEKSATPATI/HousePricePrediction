else:
#     #INTERFERNCE PHASE
#     model=joblib.load(MODEL_FILE)
#     pipeline=joblib.load(PIPELINE_FILE)

#     input_data=pd.read_csv("input.csv")
#     transfomed_input=pipeline.transform(input_data)
#     predictons=model.predict(transfomed_input)
#     input_data["median_income"]=predictons
#     input_data.to_csv("output_csv",index=False)
#     print("Interfernce complete,Results saved to output_excel")