import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag, ne_chunk



# Step 1: Read text file
with open("news.txt", "r") as file:
    text = file.read()

# Step 2: Tokenization
tokens = word_tokenize(text)

# Step 3: POS Tagging
pos_tags = pos_tag(tokens)

# Step 4: Named Entity Recognition
ner_tree = ne_chunk(pos_tags)

# Step 5: Extract entities
persons = []
organizations = []
locations = []

for subtree in ner_tree:
    if hasattr(subtree, 'label'):
        entity = " ".join([word for word, tag in subtree])

        if subtree.label() == 'PERSON':
            persons.append(entity)
        elif subtree.label() == 'ORGANIZATION':
            organizations.append(entity)
        elif subtree.label() == 'GPE':
            locations.append(entity)

# Step 6: Remove duplicates + sort
persons = sorted(set(persons))
organizations = sorted(set(organizations))
locations = sorted(set(locations))

# Step 7: Display output
print("\n" + "="*50)
print("NAMED ENTITY RECOGNITION RESULTS")
print("="*50)

print("\n🔹 PERSONS:")
for p in persons:
    print(" -", p)

print("\n🔹 ORGANIZATIONS:")
for o in organizations:
    print(" -", o)

print("\n🔹 LOCATIONS:")
for l in locations:
    print(" -", l)

print("\n" + "="*50)

# Step 8: Save output to file (for report)
with open("output.txt", "w") as f:
    f.write("="*50 + "\n")
    f.write("NAMED ENTITY RECOGNITION RESULTS\n")
    f.write("="*50 + "\n\n")

    f.write("PERSONS:\n")
    for p in persons:
        f.write(" - " + p + "\n")

    f.write("\nORGANIZATIONS:\n")
    for o in organizations:
        f.write(" - " + o + "\n")

    f.write("\nLOCATIONS:\n")
    for l in locations:
        f.write(" - " + l + "\n")

    f.write("\n" + "="*50)

print("\n✅ Output also saved in 'output.txt'")

# Step 9: Visualization (tree)
ner_tree.draw()