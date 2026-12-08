// Parametric Angled Rejection Chute for Air-Ejected Foreign Objects
// Catches cross-blown debris and funnels it into a side collection bin.

$fn = 32;

chute_w = 140;
chute_l = 160;
wall = 3.0;
side_h = 45;

difference() {
    cube([chute_w, chute_l, side_h]);
    translate([wall, -1, wall])
        cube([chute_w - 2*wall, chute_l + 2, side_h]);
}
