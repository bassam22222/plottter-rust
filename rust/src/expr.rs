//! Math expressions with the syntax and semantics of the Python app's evaluator.

const FUNCS: [(&str, usize, usize); 17] = [
    ("sin", 1, 1), ("cos", 1, 1), ("tan", 1, 1), ("asin", 1, 1), ("acos", 1, 1), ("atan", 1, 1),
    ("atan2", 2, 2), ("abs", 1, 1), ("sqrt", 1, 1), ("log", 1, 2), ("log2", 1, 1), ("log10", 1, 1),
    ("exp", 1, 1), ("pow", 2, 2), ("floor", 1, 1), ("ceil", 1, 1), ("round", 1, 2),
];

#[derive(Debug)]
enum Node {
    Num(f64),
    Var,
    Neg(Box<Node>),
    Bin(&'static str, Box<Node>, Box<Node>),
    Call(&'static str, Vec<Node>),
    If(Box<Node>, Box<Node>, Box<Node>),
    And(Box<Node>, Box<Node>),
    Or(Box<Node>, Box<Node>),
    Cmp(Box<Node>, Vec<(&'static str, Node)>),
}

#[derive(Debug)]
pub struct Expr(Node);

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(&'static str),
}

const OPS: [&str; 17] = ["**", "//", "<=", ">=", "==", "!=", "<", ">", "+", "-", "*", "/", "%", "(", ")", ",", "="];

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] | 32) == b'e' {
                let sign = matches!(b.get(i + 1), Some(b'+' | b'-')) as usize;
                if b.get(i + 1 + sign).is_some_and(u8::is_ascii_digit) {
                    i += 1 + sign;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            out.push(Tok::Num(src[s..i].parse().map_err(|_| format!("Invalid number '{}'", &src[s..i]))?));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Name(src[s..i].to_string()));
        } else if let Some(op) = OPS.iter().find(|o| src[i..].starts_with(**o)) {
            out.push(Tok::Op(op));
            i += op.len();
        } else {
            return Err(format!("Unexpected character '{}'", src[i..].chars().next().unwrap()));
        }
    }
    Ok(out)
}

struct Parser<'a> {
    t: Vec<Tok>,
    i: usize,
    var: &'a str,
}

impl Parser<'_> {
    fn op(&mut self, ops: &[&'static str]) -> Option<&'static str> {
        match self.t.get(self.i) {
            Some(Tok::Op(o)) if ops.contains(o) => {
                self.i += 1;
                Some(o)
            }
            _ => None,
        }
    }
    fn word(&mut self, w: &str) -> bool {
        let hit = matches!(self.t.get(self.i), Some(Tok::Name(n)) if n == w);
        self.i += hit as usize;
        hit
    }
    fn expect(&mut self, o: &'static str) -> Result<(), String> {
        self.op(&[o]).map(|_| ()).ok_or(format!("Expected '{o}'"))
    }
    fn ternary(&mut self) -> Result<Node, String> {
        let body = self.or()?;
        if !self.word("if") {
            return Ok(body);
        }
        let test = self.or()?;
        if !self.word("else") {
            return Err("Expected 'else'".into());
        }
        Ok(Node::If(test.into(), body.into(), self.ternary()?.into()))
    }
    fn or(&mut self) -> Result<Node, String> {
        let mut l = self.and()?;
        while self.word("or") {
            l = Node::Or(l.into(), self.and()?.into());
        }
        Ok(l)
    }
    fn and(&mut self) -> Result<Node, String> {
        let mut l = self.cmp()?;
        while self.word("and") {
            l = Node::And(l.into(), self.cmp()?.into());
        }
        Ok(l)
    }
    fn cmp(&mut self) -> Result<Node, String> {
        let l = self.sum()?;
        let mut rest = Vec::new();
        while let Some(o) = self.op(&["<=", ">=", "==", "!=", "<", ">"]) {
            rest.push((o, self.sum()?));
        }
        Ok(if rest.is_empty() { l } else { Node::Cmp(l.into(), rest) })
    }
    fn sum(&mut self) -> Result<Node, String> {
        let mut l = self.product()?;
        while let Some(o) = self.op(&["+", "-"]) {
            l = Node::Bin(o, l.into(), self.product()?.into());
        }
        Ok(l)
    }
    fn product(&mut self) -> Result<Node, String> {
        let mut l = self.unary()?;
        while let Some(o) = self.op(&["*", "//", "/", "%"]) {
            l = Node::Bin(o, l.into(), self.unary()?.into());
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Node, String> {
        match self.op(&["-", "+"]) {
            Some("-") => Ok(Node::Neg(self.unary()?.into())),
            Some(_) => self.unary(),
            None => {
                let base = self.atom()?;
                if self.op(&["**"]).is_some() {
                    return Ok(Node::Bin("**", base.into(), self.unary()?.into()));
                }
                Ok(base)
            }
        }
    }
    fn atom(&mut self) -> Result<Node, String> {
        let tok = self.t.get(self.i).cloned().ok_or("Unexpected end of expression")?;
        self.i += 1;
        match tok {
            Tok::Num(v) => Ok(Node::Num(v)),
            Tok::Op("(") => {
                let e = self.ternary()?;
                self.expect(")")?;
                Ok(e)
            }
            Tok::Op(o) => Err(format!("Unexpected '{o}'")),
            Tok::Name(n) => {
                if let Some((name, lo, hi)) = FUNCS.iter().find(|f| f.0 == n) {
                    self.expect("(")?;
                    let mut args = vec![self.ternary()?];
                    while self.op(&[","]).is_some() {
                        args.push(self.ternary()?);
                    }
                    self.expect(")")?;
                    if args.len() < *lo || args.len() > *hi {
                        return Err(format!("Wrong number of arguments for {name}()"));
                    }
                    return Ok(Node::Call(name, args));
                }
                match n.as_str() {
                    n if n == self.var => Ok(Node::Var),
                    "pi" => Ok(Node::Num(std::f64::consts::PI)),
                    "e" => Ok(Node::Num(std::f64::consts::E)),
                    "tau" => Ok(Node::Num(std::f64::consts::TAU)),
                    _ => Err(format!("Name '{n}' is not allowed (variable is '{}')", self.var)),
                }
            }
        }
    }
}

impl Expr {
    pub fn parse(src: &str, var: &str) -> Result<Self, String> {
        let mut p = Parser { t: lex(src)?, i: 0, var };
        if p.t.is_empty() {
            return Err("Expression cannot be empty".into());
        }
        let e = p.ternary()?;
        if p.i != p.t.len() {
            return Err(format!("Unexpected input after position {}", p.i));
        }
        Ok(Self(e))
    }

    pub fn eval(&self, v: f64) -> Result<f64, String> {
        eval(&self.0, v)
    }
}

fn eval(n: &Node, v: f64) -> Result<f64, String> {
    Ok(match n {
        Node::Num(x) => *x,
        Node::Var => v,
        Node::Neg(a) => -eval(a, v)?,
        Node::If(t, a, b) => eval(if eval(t, v)? != 0.0 { a } else { b }, v)?,
        Node::And(a, b) => match eval(a, v)? {
            0.0 => 0.0,
            _ => eval(b, v)?,
        },
        Node::Or(a, b) => match eval(a, v)? {
            0.0 => eval(b, v)?,
            x => x,
        },
        Node::Cmp(a, rest) => {
            let mut l = eval(a, v)?;
            for (o, b) in rest {
                let r = eval(b, v)?;
                let ok = match *o {
                    "<=" => l <= r,
                    ">=" => l >= r,
                    "==" => l == r,
                    "!=" => l != r,
                    "<" => l < r,
                    _ => l > r,
                };
                if !ok {
                    return Ok(0.0);
                }
                l = r;
            }
            1.0
        }
        Node::Bin(o, a, b) => {
            let (a, b) = (eval(a, v)?, eval(b, v)?);
            match *o {
                "+" => a + b,
                "-" => a - b,
                "*" => a * b,
                "**" => power(a, b)?,
                _ if b == 0.0 => return Err("division by zero".into()),
                "/" => a / b,
                "//" => (a / b).floor(),
                _ => a - b * (a / b).floor(),
            }
        }
        Node::Call(f, args) => {
            let a = eval(&args[0], v)?;
            let b = args.get(1).map(|b| eval(b, v)).transpose()?;
            let r = match *f {
                "sin" => a.sin(),
                "cos" => a.cos(),
                "tan" => a.tan(),
                "asin" => a.asin(),
                "acos" => a.acos(),
                "atan" => a.atan(),
                "atan2" => a.atan2(b.unwrap()),
                "abs" => a.abs(),
                "sqrt" => a.sqrt(),
                "log" => b.map_or(a.ln(), |b| a.ln() / b.ln()),
                "log2" => a.log2(),
                "log10" => a.log10(),
                "exp" => a.exp(),
                "pow" => power(a, b.unwrap())?,
                "floor" => a.floor(),
                "ceil" => a.ceil(),
                _ => {
                    let m = 10f64.powf(b.unwrap_or(0.0));
                    (a * m).round_ties_even() / m
                }
            };
            if !r.is_finite() && a.is_finite() {
                return Err(format!("math domain error in {f}({a})"));
            }
            r
        }
    })
}

fn power(a: f64, b: f64) -> Result<f64, String> {
    let r = a.powf(b);
    if !r.is_finite() && a.is_finite() && b.is_finite() {
        return Err(format!("cannot raise {a} to the power {b}"));
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str, t: f64) -> f64 {
        Expr::parse(s, "t").unwrap().eval(t).unwrap()
    }

    #[test]
    fn follows_python_precedence_and_semantics() {
        assert_eq!(ev("-2**2", 0.0), -4.0);
        assert_eq!(ev("2**3**2", 0.0), 512.0);
        assert_eq!(ev("2**-1", 0.0), 0.5);
        assert_eq!(ev("-7 % 3", 0.0), 2.0);
        assert_eq!(ev("-7 // 2", 0.0), -4.0);
        assert_eq!(ev("round(2.5)", 0.0), 2.0);
        assert_eq!(ev("1 if t > 2 else 5", 1.0), 5.0);
        assert_eq!(ev("0 < t < 2", 1.0), 1.0);
        assert_eq!(ev("1.5e2 + t", 1.0), 151.0);
    }

    #[test]
    fn rejects_bad_input() {
        for s in ["", "sin(", "x + 1", "sin()", "t t", "é", "__import__(1)"] {
            assert!(Expr::parse(s, "t").is_err(), "{s}");
        }
        for s in ["1/t", "sqrt(t-1)", "log(t)", "(t-8)**0.5"] {
            assert!(Expr::parse(s, "t").unwrap().eval(0.0).is_err(), "{s}");
        }
    }
}
