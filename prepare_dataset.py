import os  
                                                                                                                                                                                                                                                                                                            
print("===================================")
print(" FreshScan AI Dataset Analyzer ")
print("===================================")   


import os

print("===================================")
print(" FreshScan AI Dataset Analyzer ")
print("===================================")

# Path to the original dataset
dataset_path = "dataset/original/Unified_Dataset"

print("\nDataset Path:")
print(dataset_path)

# Check whether the dataset exists
if os.path.exists(dataset_path):
    print("\nDataset found successfully!")
else:
    print("\nDataset not found!")
    
# Get all produce categories
produce_categories = os.listdir(dataset_path)

print("\n=====================================")
print("Produce Categories Found :", len(produce_categories))
print("=====================================")

for index, category in enumerate(produce_categories, start=1):
    print(f"{index}. {category.title()}")
    
print("\n=====================================")
print("Image Count in Each Category")
print("=====================================")

total_fresh = 0
total_rotten = 0
grand_total = 0

for category in produce_categories:

    category_path = os.path.join(dataset_path, category)

    fresh_path = os.path.join(category_path, "fresh")
    rotten_path = os.path.join(category_path, "rotten")

    fresh_count = len(os.listdir(fresh_path))
    rotten_count = len(os.listdir(rotten_path))
    total = fresh_count + rotten_count

    total_fresh += fresh_count
    total_rotten += rotten_count
    grand_total += total

    print(f"{category.title():15} Fresh: {fresh_count:5}  Rotten: {rotten_count:5}  Total: {total:5}")
print("\n==============================================")

print(f"Total Fresh Images  : {total_fresh}")

print(f"Total Rotten Images : {total_rotten}")

print(f"Grand Total Images  : {grand_total}")

print("==============================================")