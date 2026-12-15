# Visualization goals
1. Visualizations should be first and foremost accurate to the data. 
2. Visualizations should strive to be clear, visually appealing, uncluttered, intuitive, and consistent across analyses in the codebase.
3. Visualization code should aim to modularly reuse common helper functions. This is important because it will simplify the propagation any future stylistic changes to plots from various analyses.
4. These visualizations will be later combined in the context of multi-panel figures for a scientific biology paper, suitable for publication quality in a high-impact journal.

# Visualization rules
1. Read these rules before plotting or visualizing data.
2. Ensure that plots conform to these visualization rules.
3. Use the style settings contained in viz.plotting.py.
4. Save plots as both png and pdfs.

# Visualization specifications
1. Use established libraries like matplotlib and seaborn if relevant functionality is available from those libraries.
2. If a color palette is established in viz.plotting.py, use that palette. Otherwise, represent different categories with pastel colors of variable hue and saturation. Color palettes should be consistent and visually appealing.
3. When a single parameter is varied, plot each variant with different saturations of the same color.
4. Place legends just outside of plots to the upper right corner.
5. Take the dpi (typically 300) into account when setting figure sizes.
6. Text labels (tick labels, axis labels, etc) should be clearly readable and not overlap each other. Axis text labels should not exceed the length of the axis. This may require rephrasing text/labels so that they are shorter, and/or using a newline character to split up the text into two lines. Text labels should avoid being overly detailed and emphasis should be on clarity and concision.
7. Legends should have no bounding box and should be transparent.
8. When you are first writing plotting code, after you have produced a plot, you should open it and examine it visually to determine if it conforms to these style guides. If it does not, fix the relevant issues in the plotting code, re-run the plotting, and re-examine. Continue this until the resulting plot is satisfactory.
9. Prefer to use the utility functions in plotting.py so that all plots produced have a consistent format, size, and style.
10. Conform_style() should be used after plotting code to ensure consistency.
