"""High-dimensional benchmark: a 3-stage cap-less LDO (diff pair -> common-source
gain stage -> PMOS pass device) with nested/cascaded Miller compensation
(Cm1/Rz1 around the pass stage, Cm2/Rz2 around stage 2). Architecture follows
standard 3-stage LDO practice (e.g. Leung & Mok JSSC 2000; Jeong et al. EL 2022).

Every transistor is sized independently (W and L), giving 26 design variables:
  0  W1  1  L1   (M1 input)        13 L7            -> stage-2 load
  2  W2  3  L2   (M2 input)        14 Wp 15 Lp      -> pass device
  4  W3  5  L3   (M3 mirror)       16 Wb 17 Lb      -> bias mirror
  6  W4  7  L4   (M4 mirror)       18 Iref (uA)
  8  W5  9  L5   (M5 tail)         19 R1  20 R2 (kohm)
  10 W6 11 L6   (M6 stage-2 CS)    21 Cm1 22 Rz1    (pF, kohm)
  12 W7         (M7 stage-2 load)  23 Cm2 24 Rz2    (pF, kohm)
                                   25 Cout (pF)
Returns the same six objectives as the single-stage benchmark plus feasibility
(amp devices saturated, loop regulates to its programmed target, closed-loop
peaking below threshold as a phase-margin proxy).
"""
import os, subprocess, tempfile, re
import numpy as np

NGSPICE = os.environ.get("NGSPICE_BIN", "ngspice")
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_292p.txt")
VIN = 1.8
VREF = 0.6
ILIGHT = 100e-6
IHEAVY = 5e-3

_NL = """* 3-stage cap-less LDO (26-variable)
.include {models}
Vin vin 0 {vin} AC 1
Vref vref 0 {vref} AC 0
M1 n1d vref ntail 0  nmos292p L={L1}u W={W1}u
M2 n1  vfb  ntail 0  nmos292p L={L2}u W={W2}u
M3 n1d n1d  vin vin  pmos292p L={L3}u W={W3}u
M4 n1  n1d  vin vin  pmos292p L={L4}u W={W4}u
M5 ntail vbias 0 0   nmos292p L={L5}u W={W5}u
M6 n2 n1 vin vin     pmos292p L={L6}u W={W6}u
M7 n2 vbias 0 0      nmos292p L={L7}u W={W7}u
Mp vout n2 vin vin   pmos292p L={Lp}u W={Wp}u
Mb vbias vbias 0 0   nmos292p L={Lb}u W={Wb}u
Iref vin vbias {Iref}u
R1 vout vfb {R1}k
R2 vfb 0 {R2}k
Rz1 vout nx1 {Rz1}k
Cm1 nx1 n2 {Cm1}p
Rz2 n2 nx2 {Rz2}k
Cm2 nx2 n1 {Cm2}p
Cout vout 0 {Cout}p
Iload vout 0 {ilight}
.control
set noaskquit
op
let voutL = v(vout)
let iinL = abs(i(vin))
print voutL iinL
print @m1[vgs] @m1[vds] @m1[vth]
print @m2[vgs] @m2[vds] @m2[vth]
print @m3[vgs] @m3[vds] @m3[vth]
print @m4[vgs] @m4[vds] @m4[vth]
print @m6[vgs] @m6[vds] @m6[vth]
print @m7[vgs] @m7[vds] @m7[vth]
alter Iload = {iheavy}
op
let voutH = v(vout)
print voutH
alter Iload = {ilight}
alter Vin = {vinhi}
op
let voutLine = v(vout)
print voutLine
alter Vin = {vindrop}
alter Iload = {iheavy}
op
let voutDrop = v(vout)
print voutDrop
alter Vin = {vin}
alter Iload = {ilight}
ac dec 25 100 10meg
wrdata {acfile} vdb(vout)
alter @Vin[acmag] = 0
alter @Vref[acmag] = 1
ac dec 25 10 50meg
meas ac dcg FIND vdb(vout) AT=10
meas ac peakg MAX vdb(vout)
.endc
.end
"""

PNAMES = ["W1","L1","W2","L2","W3","L3","W4","L4","W5","L5","W6","L6","W7","L7",
          "Wp","Lp","Wb","Lb","Iref","R1","R2","Cm1","Rz1","Cm2","Rz2","Cout"]


def _parse(text):
    v = {}
    for ln in text.splitlines():
        if "=" in ln and not ln.strip().startswith("*"):
            for tok in ln.replace("\t", " ").split("  "):
                tok = tok.strip()
                if tok.count("=") == 1:
                    k, val = tok.split("=")
                    try:
                        v[k.strip().lower()] = float(val.strip())
                    except ValueError:
                        pass
    return v


def simulate_ldo3(p, timeout=40):
    """p: array/list of 26 values in PNAMES order."""
    d = {k: float(v) for k, v in zip(PNAMES, p)}
    target = VREF * (1.0 + d["R1"] / d["R2"])
    out = {"valid": False, "dropout_mv": np.nan, "qpower_uw": np.nan,
           "loadreg_mv": np.nan, "linereg_mv": np.nan, "psrr_lf_db": np.nan,
           "psrr_hf_db": np.nan, "peaking_db": np.nan, "all_sat": False,
           "sat_frac": 0.0, "reg_err": np.nan, "vout": np.nan, "target": target}
    with tempfile.TemporaryDirectory() as td:
        acf = os.path.join(td, "ac.txt")
        nl = _NL.format(models=MODELS, vin=VIN, vref=VREF, ilight=ILIGHT,
                        iheavy=IHEAVY, vinhi=VIN + 0.3, vindrop=target + 0.15,
                        acfile=acf, **d)
        cir = os.path.join(td, "l3.cir")
        open(cir, "w").write(nl)
        try:
            r = subprocess.run([NGSPICE, "-b", cir], capture_output=True,
                               text=True, timeout=timeout)
        except Exception:
            return out
        v = _parse(r.stdout + "\n" + r.stderr)
        for key in ("dcg", "peakg"):
            mt = re.search(rf"\b{key}\b\s*=\s*([-\d.eE+]+)", r.stdout)
            if mt:
                v[key] = float(mt.group(1))
        if "voutl" not in v:
            return out
        voutL = v["voutl"]; out["vout"] = voutL
        idiv = voutL / ((d["R1"] + d["R2"]) * 1e3)
        iamp = max(v.get("iinl", np.nan) - ILIGHT - idiv, 1e-9)
        out["qpower_uw"] = VIN * iamp * 1e6
        if "vouth" in v:
            out["loadreg_mv"] = abs(voutL - v["vouth"]) * 1e3
        if "voutline" in v:
            out["linereg_mv"] = abs(v["voutline"] - voutL) * 1e3
        if "voutdrop" in v:
            out["dropout_mv"] = max(0.0, (target - v["voutdrop"])) * 1e3
        sat = True; nsat = 0; ndev = 6
        for m in ("m1", "m2", "m3", "m4", "m6", "m7"):
            vgs = abs(v.get(f"@{m}[vgs]", np.nan)); vds = abs(v.get(f"@{m}[vds]", np.nan))
            vth = abs(v.get(f"@{m}[vth]", np.nan))
            ok = (np.isfinite(vgs) and vgs >= vth and vds >= (vgs - vth))
            nsat += int(ok)
            if not ok:
                sat = False
        out["all_sat"] = bool(sat)
        out["sat_frac"] = nsat / ndev
        out["reg_err"] = abs(voutL - target) / target
        if os.path.exists(acf):
            try:
                dd = np.loadtxt(acf); f, vdb = dd[:, 0], dd[:, 1]
                out["psrr_lf_db"] = float(np.interp(1e3, f, vdb))
                out["psrr_hf_db"] = float(np.interp(1e6, f, vdb))
            except Exception:
                pass
        if "peakg" in v and "dcg" in v:
            out["peaking_db"] = float(v["peakg"] - v["dcg"])
        regulates = abs(voutL - target) < 0.02 * target and 0.8 < voutL < 1.6
        stable = np.isfinite(out["peaking_db"]) and out["peaking_db"] < 6.0
        out["valid"] = bool(sat and regulates and stable
                            and np.isfinite(out["psrr_lf_db"]))
    return out


if __name__ == "__main__":
    nominal = [10,0.5, 10,0.5, 20,0.5, 20,0.5, 20,0.5, 40,0.5, 10,0.5,
               300,0.5, 20,0.5, 20, 100,100, 30,8, 8,5, 100]
    print("n_vars =", len(nominal))
    r = simulate_ldo3(nominal)
    for k, vv in r.items():
        print(f"{k:12s}: {vv}")
