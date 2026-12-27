// The turtletoy.net drawing API. `line` hands a stroke to Rust and is false once there are too many.
(line, seed) => {
    const number = v => {
        v = +v;
        if (!Number.isFinite(v)) throw new TypeError("the turtle needs a number here");
        return v;
    };
    const point = (x, y) => Array.isArray(x) ? [number(x[0]), number(x[1])] : [number(x), number(y)];
    const degrees = r => { const d = r * (180 / Math.PI) % 360; return d < 0 ? d + 360 : d; };

    class Turtle {
        #x = 0; #y = 0; #angle = 0; #down = true; #full = 360;

        #turn(a) { this.#angle += number(a) * (2 * Math.PI / this.#full); }
        #to(x, y) {
            if (this.#down && !line(this.#x, this.#y, x, y)) throw new RangeError("the drawing has too many lines");
            this.#x = x; this.#y = y;
        }

        #go(d) { d = number(d); this.#to(this.#x + Math.cos(this.#angle) * d, this.#y + Math.sin(this.#angle) * d); }

        forward(d) { this.#go(d); }
        backward(d) { this.#go(-d); }
        right(a) { this.#turn(-a); }
        left(a) { this.#turn(a); }
        penup() { this.#down = false; }
        pendown() { this.#down = true; }
        goto(x, y) { this.#to(...point(x, y)); }
        jump(x, y) { [this.#x, this.#y] = point(x, y); }
        setheading(a) { this.#angle = 0; this.#turn(a); }
        setx(x) { this.#to(number(x), this.#y); }
        sety(y) { this.#to(this.#x, number(y)); }
        home() { this.#to(0, 0); this.#angle = 0; }
        circle(radius, extent = this.#full, steps = Math.max(8, Math.ceil(Math.abs(extent) * 360 / this.#full / 5))) {
            radius = number(radius); extent = number(extent); steps = Math.trunc(number(steps));
            if (steps <= 0 || radius === 0) return;
            const step = Math.abs(extent) / steps;
            const chord = 2 * Math.abs(radius) * Math.sin(step * (2 * Math.PI / this.#full) / 2);
            for (let i = 0; i < steps; i++) {
                this.#turn(radius >= 0 ? step : -step);
                this.#go(chord);
            }
        }
        position() { return [this.#x, this.#y]; }
        xcor() { return this.#x; }
        ycor() { return this.#y; }
        heading() { return degrees(this.#angle) * this.#full / 360; }
        isdown() { return this.#down; }
        distance(x, y) { [x, y] = point(x, y); return Math.hypot(x - this.#x, y - this.#y); }
        towards(x, y) { [x, y] = point(x, y); return degrees(Math.atan2(y - this.#y, x - this.#x)) * this.#full / 360; }
        degrees(n = 360) { this.#full = number(n); }
        radians() { this.#full = 2 * Math.PI; }
        fullCircle() { return this.#full; }
        clone() {
            const t = new Turtle();
            t.#x = this.#x; t.#y = this.#y; t.#angle = this.#angle; t.#down = this.#down; t.#full = this.#full;
            return t;
        }
    }
    const names = {
        forward: "fd", backward: "bk back", right: "rt", left: "lt", penup: "pu up", pendown: "pd down",
        goto: "setpos setposition", jump: "jmp", setheading: "seth", position: "pos", xcor: "x", ycor: "y", heading: "h",
    };
    for (const [name, others] of Object.entries(names)) {
        for (const other of others.split(" ")) Turtle.prototype[other] = Turtle.prototype[name];
    }

    let s = seed >>> 0;
    Math.random = () => {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        return s / 0x80000000;
    };
    Object.assign(globalThis, { Turtle, Canvas: { setpenopacity() {} }, console: { log() {} } });
}
