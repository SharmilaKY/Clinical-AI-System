import sqlite3
import matplotlib.pyplot as plt
import os


def generate_chart():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT disease FROM patients"
    )

    diseases = cursor.fetchall()

    conn.close()

    disease_list = [
        disease[0]
        for disease in diseases
        if disease[0]
    ]

    counts = {}

    for disease in disease_list:

        counts[disease] = counts.get(
            disease,
            0
        ) + 1

    if not counts:
        return

    os.makedirs(
        "static",
        exist_ok=True
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        counts.keys(),
        counts.values()
    )

    plt.title(
        "Disease Distribution"
    )

    plt.xlabel(
        "Disease"
    )

    plt.ylabel(
        "Number of Patients"
    )

    plt.tight_layout()

    plt.savefig(
        "static/chart.png"
    )

    plt.close()