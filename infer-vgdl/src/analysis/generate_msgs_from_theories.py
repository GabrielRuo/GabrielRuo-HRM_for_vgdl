from openai import OpenAI
import os
from time import sleep
from src.utils import get_repo_path
import json

# Set up your OpenAI API key
repo_path = get_repo_path()
with open(repo_path + '.api_openai', 'r') as f:
    api_key = f.read()


path = "/home/cedric/Downloads/prompts.json"

with open(path, 'r') as f:
    data = json.load(f)


client = OpenAI(
    # This is the default and can be omitted
    api_key=api_key
)

def query_openai(prompt):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Simply complete the message of the user by proposing a description of the last game to be sent "
                                              "to another player. Don't make extrapolations, just describe what you know about the game. Directly start with the game description "
                                              "without any preamble."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1000,  # Adjust as needed
            n=1,
            stop=['Second best description'],
            temperature=0.5,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def main():
    output_path = repo_path + "/data_input/descriptions_gpt4/"

    for game, game_data in data.items():
        print(f'\n\n-------------------------------------\nDescription for game {game}')
        for seed, prompt in game_data.items():
            print(f'\n----\nSeed {seed + 1}')
            description = query_openai(prompt)
            if description:
                print(description)
                with open(f'{output_path}{game}_{seed}.txt', 'w') as f:
                    f.write(description)


if __name__ == "__main__":
    main()
