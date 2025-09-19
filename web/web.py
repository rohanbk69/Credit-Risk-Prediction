import streamlit as st
import joblib 
import pandas as pd


model=joblib.load('./saved/model.pkl')
encode=joblib.load('./saved/encode.pkl')

st.title('Credit Risk Prediction')
st.header('Predict whether to approve/reject a loan')

age=st.slider('Enter your Age ',18,100,30)

income=st.slider('Enter your Income ',0,200000,55555)

loan_amt=st.slider('How much loan do you want',0,200000,11111)

crdt_score=st.slider('Credit score ',0,1000,743)

mnth_emplyd=st.slider('Months Employed ',0,150,21)

num_crd_lin=st.slider('Num Credit Lines',0,5,3)

interest_rt=st.slider('Interest Rate',min_value=0.0,max_value=24.9,value=4.81,step=0.01)

loan_term=st.slider('Loan Term',0,60,36)

dti_ratio=st.slider('DTI Ratio ',min_value=0.0,max_value=0.99,value=0.66,step=0.01)

education=st.selectbox('Education level ',("Bachelor's","Master's","High School","phD"))

emp_type=st.selectbox("Employment type ",('Full-time','Unemployed','Self-employed','Part-time'))

status=st.selectbox('Marital status ',('Divorced','Married','Single'))

mortgage=st.selectbox('Has Mortgage ?',('Yes','No'))

dependent=st.selectbox('Has Dependents ?',('Yes','No'))

loan_prp=st.selectbox('Loan Purpose ',('Other','Auto','Business','Home','Education'))

cosigner=st.selectbox('Has CoSigner ?',('Yes','No'))

input_df=pd.DataFrame([{
    'Age':age,
    'Income':income,
    'LoanAmount':loan_amt,
    'CreditScore':crdt_score,
    'MonthsEmployed':mnth_emplyd,
    'NumCreditLines':num_crd_lin,
    'InterestRate':interest_rt,
    'LoanTerm':loan_term,
    'DTIRatio':dti_ratio,
    'Education':education,
    'EmploymentType':emp_type,
    'MaritalStatus':status,
    'HasMortgage':mortgage,
    'HasDependents':dependent,
    'LoanPurpose':loan_prp,
    'HasCoSigner':cosigner
}])

encoded_input=encode.transform(input_df)

prediction=model.predict(encoded_input)

if st.button('Predict Loan Approval'):
    if prediction[0]==1:
        st.balloons()
        st.success('Loan Approved')
        
    else:
        st.error("Loan Rejected")



