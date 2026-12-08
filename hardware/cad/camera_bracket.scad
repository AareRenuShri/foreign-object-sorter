// Parametric Overhead Camera Bracket for Raspberry Pi Camera / USB Cam
// Rigidly holds camera 280mm above conveyor belt with M3 mounting slots.

$fn = 36;

arm_len = 135;
arm_w = 26;
thick = 5;
m3_hole = 3.3;

difference() {
    union() {
        // Vertical 2020 extrusion flange
        cube([arm_w, thick, 36]);
        // Horizontal cantilever arm with stiffening rib
        cube([arm_w, arm_len, thick]);
        translate([arm_w/2 - 2, thick, thick])
            cube([4, arm_len - 18, 12]);
        // Camera plate
        translate([-8, arm_len - 28, 0])
            cube([arm_w + 16, 28, thick]);
    }
    // Extrusion M4 holes
    translate([arm_w/2, -1, 18])
        rotate([-90, 0, 0])
            cylinder(h = thick + 2, d = 4.3);
    // Camera M3 mounting slots
    for (x = [-2, arm_w + 2]) {
        translate([x, arm_len - 14, -1])
            cylinder(h = thick + 2, d = m3_hole);
    }
    // Center lens cutout
    translate([arm_w/2, arm_len - 14, -1])
        cylinder(h = thick + 2, d = 14);
}
