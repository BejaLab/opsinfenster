from pymol import cmd
from sys import argv

template_file, query_file, png_file = argv[1:]

cmd.load(template_file)
cmd.load(query_file, object = "query", zoom = 0)
cmd.super("query", "XR")
cmd.delete("XR")
cmd.show_as("surface")

cmd.ray(width = 800, height = 600)
cmd.png(png_file)
