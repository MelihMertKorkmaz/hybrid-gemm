# Sourced by final.sh and load_test.sh: screen off and on, on the GNOME desktop or on a text console.
# Quietest way to run a benchmark (no desktop, about 10 % of a CPU less in the background):
#   log out, Ctrl+Alt+F3, log in, start the script there, don't touch the laptop.
gnome="org.gnome.Mutter.DisplayConfig /org/gnome/Mutter/DisplayConfig org.gnome.Mutter.DisplayConfig PowerSaveMode"
on_console() { [[ $(tty) == /dev/tty[0-9]* ]]; }
screen_off() {
    if on_console; then
        setterm --term linux --blank force > "$(tty)" < "$(tty)"
    else
        screen_before=$(busctl --user get-property $gnome | cut -d' ' -f2)
        busctl --user set-property $gnome i 3
    fi
}
screen_back() {
    if on_console; then
        setterm --term linux --blank poke > "$(tty)" < "$(tty)"
    else
        busctl --user set-property $gnome i "${screen_before:-0}"
    fi
}
