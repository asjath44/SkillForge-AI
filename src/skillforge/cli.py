import argparse, json
from .predict import predict_one
DEMO = {"BusinessTravel":"Travel_Frequently","DailyRate":800,"Department":"Sales","DistanceFromHome":24,
  "Education":3,"EducationField":"Marketing","EnvironmentSatisfaction":2,"HourlyRate":60,"JobInvolvement":2,
  "JobLevel":2,"JobRole":"Sales Representative","JobSatisfaction":2,"MonthlyIncome":2800,"MonthlyRate":12000,
  "NumCompaniesWorked":4,"OverTime":"Yes","PercentSalaryHike":12,"PerformanceRating":3,"RelationshipSatisfaction":3,
  "StockOptionLevel":0,"TotalWorkingYears":6,"TrainingTimesLastYear":1,"WorkLifeBalance":2,"YearsAtCompany":2,
  "YearsInCurrentRole":1,"YearsSinceLastPromotion":2,"YearsWithCurrManager":1}
def main():
    ap = argparse.ArgumentParser(prog="skillforge"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--json", help="employee JSON object"); a = ap.parse_args()
    emp = DEMO if a.demo or not a.json else json.loads(a.json)
    print(json.dumps(predict_one(emp), indent=2))
if __name__ == "__main__": main()
