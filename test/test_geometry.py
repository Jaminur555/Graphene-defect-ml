from ase.build import graphene_nanoribbon
from ase.visualize import view
from ase.io import write

print("Building graphene nanoribbon...")

ribbon = graphene_nanoribbon(2, 10, type='armchair', saturated=False, C_C=1.42, vacuum=15.0)

print("Number of atoms:", len(ribbon))

# Save structure
write("graphene.xyz", ribbon)

print("Opening ASE visualization...")

view(ribbon)

print("Visualization command completed.")
