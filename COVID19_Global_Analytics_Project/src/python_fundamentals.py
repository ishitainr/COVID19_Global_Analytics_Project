"""Module 2 companion: basic Python and data structures using COVID-19 examples."""

# Primitive data types
country = "India"                 # string
reported_cases = 45000000         # integer (illustrative value)
case_rate = 32000.5               # float (illustrative value)
data_available = True            # boolean

# Lists, tuples, sets and dictionaries
countries = ["India", "Brazil", "Japan"]
metrics = ("new_cases", "new_deaths", "vaccinations")  # immutable tuple
unique_countries = set(countries)                         # unique values
country_summary = {"India": 45_000_000, "Brazil": 37_000_000}

# Indexing, slicing and iteration
first_country = countries[0]
selected_countries = countries[:2]
for name in countries:
    print(name)

# Conditions and loops
if data_available and reported_cases > 0:
    print(f"Data is available for {country}")

for metric in metrics:
    print("Analyzing:", metric)

# Functions and exception handling
def cases_per_million(cases, population):
    """Return reported cases per million people."""
    try:
        if population <= 0:
            raise ValueError("Population must be greater than zero")
        return (cases / population) * 1_000_000
    except TypeError as exc:
        print("Invalid input type:", exc)
        return None

# List comprehension and lambda
case_rates = [cases_per_million(c, p) for c, p in [(1000, 100000), (5000, 200000)]]
ranked = sorted(country_summary.items(), key=lambda item: item[1], reverse=True)

# File handling: save a small text summary
if __name__ == "__main__":
    print("Cases per million:", case_rates)
    print("Country ranking:", ranked)
    try:
        with open("covid_python_demo.txt", "w", encoding="utf-8") as file:
            file.write(f"Countries analyzed: {', '.join(countries)}\\n")
            file.write(f"Example rate: {cases_per_million(1000, 100000):.2f} per million\\n")
    except OSError as exc:
        print("Could not write summary:", exc)
