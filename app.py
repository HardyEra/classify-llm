import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from tavily import TavilyClient

st.title("Classify Claims")
st.write("Write/paste a text to find its type!")

llm = ChatGroq(
    api_key=os.getenv("GROQ_API"),
    model = "llama-3.1-8b-instant",
    temperature=0
)

claim=st.text_input("Enter a claim:")

claim_type_prompt = PromptTemplate(
    input_variables =["claim"],
    template="""
    Classify the given claim into exactly one category:
     FACTUAL,
     OPINION,
     PREDICTION,
     STATISTICAL

    RULES:
    Factual: verifiable past or present facts
    Opinion: a commentry on a topic or a something driven by emotion
    Prediction: telling something about the future that cant be proved
    Statistical: includes numbers, quantities, percentages or metrics (even though it might be factual)

    claim:
    {claim}

    Return only one category name
    """
)
classify_chain = claim_type_prompt | llm | StrOutputParser()

if st.button("Classify Claims!"):
    if claim.strip()=="":
        st.warning("Please give input first!")
    else:
        with st.spinner("Classifying"):
                    results = classify_chain.invoke({
                        "claim":claim,
                    })
    st.success(f"Claim Type: {results}")
