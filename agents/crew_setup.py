from crewai import Task, Crew

from agents.patient_agent import patient_agent
from agents.disease_agent import disease_agent
from agents.risk_agent import risk_agent
from agents.medicine_agent import medicine_agent
from agents.report_agent import report_agent


def run_agents(patient_data):

    # Patient Analysis
    patient_task = Task(
        description=f"""
        Analyze the following patient information:

        {patient_data}

        Provide a clear summary of symptoms,
        age, gender, BMI, and general condition.
        """,
        expected_output="Detailed patient condition summary",
        agent=patient_agent
    )

    # Disease Prediction
    disease_task = Task(
        description=f"""
        Predict the most likely disease
        based on the following patient data:

        {patient_data}
        """,
        expected_output="Predicted disease with explanation",
        agent=disease_agent
    )

    # Risk Assessment
    risk_task = Task(
        description=f"""
        Assess the health risk level
        for the following patient:

        {patient_data}
        """,
        expected_output="Risk level (Low, Medium, High)",
        agent=risk_agent
    )

    # Medicine Recommendation
    medicine_task = Task(
        description=f"""
        Recommend medicines and precautions
        based on the patient's symptoms.

        {patient_data}
        """,
        expected_output="Medicine recommendations and advice",
        agent=medicine_agent
    )

    # Final Report Generation
    report_task = Task(
        description="""
        Create a complete medical report
        using the outputs from all previous tasks.
        """,
        expected_output="Comprehensive medical report",
        agent=report_agent,
        context=[
            patient_task,
            disease_task,
            risk_task,
            medicine_task
        ]
    )

    crew = Crew(
        agents=[
            patient_agent,
            disease_agent,
            risk_agent,
            medicine_agent,
            report_agent
        ],
        tasks=[
            patient_task,
            disease_task,
            risk_task,
            medicine_task,
            report_task
        ],
        verbose=True
    )

    result = crew.kickoff()

    return result