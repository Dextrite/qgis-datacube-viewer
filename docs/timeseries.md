# Timeseries

![Three pixels picked on the map, each adding a line to the Timeseries panel, then the hover readout](img/timeseries.gif)

## Picking a pixel

Right-click a datacube layer on the map and choose **Datacube Viewer: Show
Series**, then an axis (**Along time**, **Along sensor**, ...). The values of the
pixel under the click, through every step of that axis, are added to the
**Datacube Timeseries** panel, and a marker in the line's colour and shape shows the
pixel on the map. Each pick adds another line, so you can compare places one by one.
Where several datacube layers cover the click, the menu lists each, with the selected
layer first. The menu shows with the Pan tool and with the panel's **Pick** tool.

The **Plot Series** button (in the toolbar and under **Raster → Datacube Viewer**)
shows and hides the panel. **Pick** in the panel's top row switches to a map tool that
adds the pixel under every left click along the axis the panel is showing; it stays on
until you choose another map tool or press **Pick** again.

Two options under **Settings → Options → Datacube Viewer → Show Series menu** shape
the menu. **Layers offered** chooses which layers it lists: the ones *selected* in the
Layers panel, the *visible* ones (the default) or *all* datacube layers of the
project. **Arrangement** is *joint* (the default: every layer in one list, as above) or
*per variable*: the menu first lists the variables' names, and each opens the axes of
the layers that hold it. In that arrangement a pick adds only that variable, where the
joint menu adds every variable of the layer.

A pick still reading after 5 seconds shows its progress above the map, with
**Cancel**; how long it takes depends largely on how the data is chunked. Closing
that message does not stop the read.

## The slice of the other axes

A series along time still has to be at *some* slice of the other axes, say a sensor or
a depth. By default it **follows the slider**: it shows the slice the layer's sliders
are on, is drawn dashed, and is read again, in the background, shortly after the
sliders stop moving. Its **Slice** column ends in ↻. Move the sensor slider and the
series becomes the other sensor's.

Right-click a series in the list and untick **Follow the slider** to **pin** it at the
slice it shows now; tick it again to follow. In **Settings → Options → Datacube
Viewer → New series**, choose whether new series follow or stay at the slice they were
picked at.

**Apply to sensor…** (or whichever axis the series holds) in the same menu makes a
pinned series for each value you tick, at the same pixel, each in a colour and marker
of its own and named after its value. The values offered are those of the layer's
subset; a value a pinned series is already at starts unticked. The series that was
right-clicked keeps its own setting. Following and the copies' names are saved with
the project.

## What is read

The other axes are held at the layer's sliders, as of the pick or following them
(see above), and the list under the plot says where (**Slice**, for example `sensor=AMSR2`, or `sensor=2` for an axis without labels). Values are read at full
resolution, like Identify, with scale factors applied; nodata steps leave a gap in
the line. A time axis is spaced by date, so a gap in acquisitions shows as one; a
numeric axis is spaced by value; other axes, such as sensor names, step evenly.

## The plot

Hover to read every line's value at that step, scroll to zoom the horizontal axis,
drag to pan and double-click to see everything again. Pointing at a line, or at its row
in the list, draws it thicker with larger points, fades the others and enlarges its
pixel's marker on the map. Pointing at a marker on the map does the same the other
way round, singling out the lines of that pixel. Double-click a series' name in the list (or press **F2**) to rename it; an empty name
restores the default. Untick a series to hide it, and **Remove** or **Clear** to
take it off the plot and the map; **Del**, or right-click in the list, removes the
selected rows. Removing a layer from the project removes its series too. The picks are saved
with the project (a pixel, an axis and a name, not the values) and read again from the
layers when it opens; a layer that is not available is left out, with a message. Right-clicking a marker on the map offers **Remove
Series** for that pixel's lines. There is no limit to the number of lines. Colours and
marker shapes repeat after the palette's last colour, with another shape each round.
**Style** switches the palette, categorical (the default, a colour-blind safe one,
Tableau 10) or sequential (Viridis, Plasma); the choice is remembered. Series along
different axes are kept apart: **Axis** switches which ones are plotted. **Export** copies the values to
the clipboard or saves them as CSV (one row per series and step), or saves the plot
as an image.

Right-click the header of the list under the plot to choose which columns (**Pixel**,
**Slice**, **Valid**) to show. The choice is remembered between sessions.
