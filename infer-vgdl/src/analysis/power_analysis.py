from src.analysis.plot_humans import extract_results, data_path

results = extract_results(data_path)

games = list(results.keys())
for g in games:
    
stop = 1
