// Parametric 3D-Printable Air-Jet Nozzle Mount (Fusion 360 / OpenSCAD reference)
// Mounts onto 2020 aluminum extrusion rail and aims a 6mm push-to-connect nozzle at 35 deg.

$fn = 48;

rail_w = 20.4;
wall = 4.0;
nozzle_od = 8.4;     // 6mm pneumatic fitting OD
mount_angle = 35;    // degrees downward toward belt
m4_hole = 4.3;

difference() {
    union() {
        // 2020 extrusion U-clamp
        cube([rail_w + 2*wall, 28, rail_w + wall]);
        // Angled nozzle boss
        translate([rail_w/2 + wall, 14, rail_w + wall])
            rotate([0, mount_angle, 0])
                cylinder(h = 34, d = nozzle_od + 2*wall);
    }
    // Extrusion channel
    translate([wall, -1, -1])
        cube([rail_w, 30, rail_w + 1]);
    // Nozzle bore
    translate([rail_w/2 + wall, 14, rail_w + wall - 2])
        rotate([0, mount_angle, 0])
            cylinder(h = 40, d = nozzle_od);
    // M4 mounting bolts
    for (y = [7, 21]) {
        translate([-1, y, rail_w/2])
            rotate([0, 90, 0])
                cylinder(h = rail_w + 2*wall + 2, d = m4_hole);
    }
}
