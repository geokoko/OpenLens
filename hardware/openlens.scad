/*
 * OpenLens — concept model for component placement, not a manufacturable design.
 * Real dimensions: Raspberry Pi Zero 2 W outline 65 x 30 mm;
 * OLED panel datasheet outline 26.7 x 19.26 x 1.45 mm.
 * All other dimensions, clearances, details and placements are placeholders.
 * Units: mm. +x = wearer's RIGHT, +y = rear, +z = up; front faces -y.
 * Board and battery lie in yz planes outside the temples. OLED emits toward
 * -x; the combiner turns that nominal ray toward +y (the wearer's right eye).
 * Optical alignment and electronics are illustrative, not engineered.
 */

// Frame and lenses — placeholder dimensions.
frame_width = 140;
frame_height = 45;
frame_depth = 5;
lens_width = 50;
lens_height = 38;
lens_radius = 7;
lens_thickness = 0.65;
ring_width = 58;
ring_radius = 10;
bridge_width = 18;
bridge_height = 5;
bridge_z = 9;
hinge_height = 10;
hinge_z = 8;
hinge_overlap = 2;

// Temples — placeholder dimensions and placement.
temple_length = 140;
temple_thickness = 5;
temple_height = 12;
temple_z = 8;

// Raspberry Pi Zero 2 W: real outline; placeholder assembled thickness/details.
board_length = 65;             // Real board outline, along y.
board_height = 30;             // Real board outline, along z.
board_thickness = 5;           // Placeholder envelope including components.
board_front_y = 9;             // Placeholder placement.
board_z = 4;                   // Placeholder placement.
board_chip_length = 14;        // Placeholder visible chip detail.
board_chip_height = 12;        // Placeholder visible chip detail.
board_chip_depth = 0.7;        // Placeholder detail above envelope.
board_chip_offset_y = 27;      // Placeholder placement on board.

// Battery — all placeholder dimensions and placement.
battery_length = 50;
battery_height = 30;
battery_thickness = 6;
battery_front_y = 9;
battery_z = 4;

// Camera and status LED — all placeholder dimensions and placement.
camera_width = 9;
camera_height = 9;
camera_depth = 6;
camera_x = 63;
camera_z = 18;
camera_lens_diameter = 5.5;
camera_lens_depth = 1;
led_diameter = 3;
led_depth = 2;
led_gap = 2;

// Microphone — all placeholder dimensions and placement.
microphone_width = 20;
microphone_height = 8;
microphone_depth = 5;
microphone_x = -58;
microphone_z = 16;
microphone_port_diameter = 2;
microphone_port_depth = 0.3;

// OLED: real datasheet outline; placeholder placement and active-area inset.
oled_width = 26.7;             // Real outline, along y when mounted.
oled_height = 19.26;           // Real outline, along z.
oled_thickness = 1.45;         // Real outline, along x.
oled_front_y = 5;             // Placeholder placement behind frame.
oled_z = 0;                   // Placeholder placement.
oled_border = 1.5;            // Placeholder active-area border.
oled_screen_depth = 0.05;      // Placeholder surface detail.

// See-through combiner — all placeholder dimensions and placement.
combiner_width = 22;
combiner_height = 16;
combiner_thickness = 1;
combiner_angle = 45;           // Placeholder yaw; normal bisects -x and +y.
combiner_y = oled_front_y + oled_width / 2;
combiner_z = oled_z;

// Earphone and stalk — all placeholder dimensions and placement.
earphone_diameter = 10;
earphone_length = 6;
earphone_rear_inset = 20;
earphone_z = -15;
stalk_diameter = 3;

// Display quality and palette (unitless).
curve_facets = 64;
frame_color = [0.76, 0.78, 0.80];
lens_color = [0.68, 0.88, 0.94, 0.16];
board_color = [0.10, 0.48, 0.25];
battery_color = [1.00, 0.53, 0.12];
camera_color = [0.07, 0.08, 0.10];
led_color = [1.00, 0.08, 0.08];
microphone_color = [0.57, 0.24, 0.76];
oled_color = [0.08, 0.31, 0.90];
oled_screen_color = [0.20, 0.62, 1.00];
combiner_color = [0.30, 0.76, 1.00, 0.36];
earphone_color = [1.00, 0.27, 0.12];

// Derived dimensions/coordinates from the placeholder layout above.
lens_x = (lens_width + bridge_width) / 2;
temple_x = (frame_width - temple_thickness) / 2;
temple_inner_x = frame_width / 2 - temple_thickness;
temple_start_y = frame_depth / 2;
earphone_y = temple_start_y + temple_length - earphone_rear_inset;
hinge_inner_x = lens_x + ring_width / 2 - hinge_overlap;
hinge_width = frame_width / 2 - hinge_inner_x;
$fn = curve_facets;

module rounded_rectangle(width, height, radius) {
    hull()
        for (u = [-1, 1], v = [-1, 1])
            translate([u * (width / 2 - radius), v * (height / 2 - radius)])
                circle(r = radius);
}

// Map a 2D x/z profile to a centered extrusion along y.
module front_extrusion(depth) {
    rotate([90, 0, 0]) linear_extrude(height = depth, center = true) children();
}

module frame_front() {
    color(frame_color) front_extrusion(frame_depth) union() {
        for (side = [-1, 1]) {
            translate([side * lens_x, 0]) difference() {
                rounded_rectangle(ring_width, frame_height, ring_radius);
                rounded_rectangle(lens_width, lens_height, lens_radius);
            }
            translate([side * (hinge_inner_x + hinge_width / 2), hinge_z])
                square([hinge_width, hinge_height], center = true);
        }
        translate([0, bridge_z])
            rounded_rectangle(bridge_width, bridge_height, bridge_height / 2);
    }
}

module lens(side) {
    color(lens_color) translate([side * lens_x, 0, 0])
        front_extrusion(lens_thickness)
            rounded_rectangle(lens_width, lens_height, lens_radius);
}

module temple(side) {
    color(frame_color)
        translate([side * temple_x, temple_start_y + temple_length / 2, temple_z])
            cube([temple_thickness, temple_length, temple_height], center = true);
}

module raspberry_pi() {
    color(board_color)
        translate([frame_width / 2 + (board_thickness - board_chip_depth) / 2,
                   board_front_y + board_length / 2, board_z])
            cube([board_thickness - board_chip_depth, board_length, board_height], center = true);
    color(camera_color)
        translate([frame_width / 2 + board_thickness - board_chip_depth / 2,
                   board_front_y + board_chip_offset_y, board_z])
            cube([board_chip_depth, board_chip_length, board_chip_height], center = true);
}

module battery() {
    color(battery_color)
        translate([-frame_width / 2 - battery_thickness / 2,
                   battery_front_y + battery_length / 2, battery_z])
            cube([battery_thickness, battery_length, battery_height], center = true);
}

module camera() {
    color(camera_color)
        translate([camera_x, -frame_depth / 2 - (camera_depth - camera_lens_depth) / 2, camera_z])
            cube([camera_width, camera_depth - camera_lens_depth, camera_height], center = true);
    color([0.18, 0.24, 0.29])
        translate([camera_x, -frame_depth / 2 - camera_depth + camera_lens_depth, camera_z])
            rotate([90, 0, 0]) cylinder(d = camera_lens_diameter, h = camera_lens_depth);
}

module status_led() {
    color(led_color)
        translate([camera_x - camera_width / 2 - led_gap - led_diameter / 2,
                   -frame_depth / 2, camera_z])
            rotate([90, 0, 0]) cylinder(d = led_diameter, h = led_depth);
}

module microphone() {
    color(microphone_color)
        translate([microphone_x, -frame_depth / 2 - microphone_depth / 2, microphone_z])
            cube([microphone_width, microphone_depth, microphone_height], center = true);
    color(camera_color)
        translate([microphone_x, -frame_depth / 2 - microphone_depth, microphone_z])
            rotate([90, 0, 0]) cylinder(d = microphone_port_diameter, h = microphone_port_depth);
}

module oled_panel() {
    color(oled_color)
        translate([temple_inner_x - oled_thickness / 2,
                   oled_front_y + oled_width / 2, oled_z])
            cube([oled_thickness, oled_width, oled_height], center = true);
    color(oled_screen_color)
        translate([temple_inner_x - oled_thickness - oled_screen_depth / 2,
                   oled_front_y + oled_width / 2, oled_z])
            cube([oled_screen_depth, oled_width - 2 * oled_border,
                  oled_height - 2 * oled_border], center = true);
}

module combiner() {
    color(combiner_color)
        translate([lens_x, combiner_y, combiner_z]) rotate([0, 0, combiner_angle])
            cube([combiner_width, combiner_thickness, combiner_height], center = true);
}

module earphone() {
    color(frame_color)
        translate([temple_x, earphone_y, earphone_z])
            cylinder(d = stalk_diameter, h = temple_z - earphone_z);
    color(earphone_color)
        translate([temple_x, earphone_y, earphone_z]) rotate([0, -90, 0])
            cylinder(d = earphone_diameter, h = earphone_length);
}

frame_front();
for (side = [-1, 1]) temple(side);
raspberry_pi();
battery();
camera();
status_led();
microphone();
oled_panel();
earphone();
// Draw transparent plates last so the preview preserves parts behind them.
combiner();
for (side = [-1, 1]) lens(side);
