#= mask_terms.jl
Step 12 of wave_mean_flow.jl: the analysis mask for the An / Rn energy terms (steps 10, 11), and the masked area
integrals of every term. The term files themselves are left as they are (the mask is applied when they are read).

Points dropped (mask = 0):
  edge    the outer row / column of rho points (already NaN in the terms from grad2d / hor_deriv)
  sponge  the sponge layer: with sponge_file (the run's sponge_wrt, e.g. design_1124: 37 points on the open west,
          north, east boundaries, none on the closed south) the points where sponge_wrt > 0; without it a fixed
          SPONGE-point band on all 4 sides (0801: 55 points, no sponge_wrt output)
  shelf   h < HMIN (200 m): N² near the 1e-7 floor of step 4 and c ~ 1e-3 m/s, so the 1/c² .. 1/c⁵ factors of
          An3 - An5 and Rn3 blow up there (~1e4 times their deep-water size)
Kept (mask = 1): the interior with h >= HMIN. The edge lies inside the sponge, so it is only listed separately.

Output:
  mean_root/mask/mask_h<HMIN>_sp<SPONGE>.nc: mask (xi_rho, eta_rho) Int8 1 = kept, and the flags edge, sponge, shelf
      (Int8), h, area dA = 1/(pm pn) [m2]
  mean_root/mask/AnRn_area_h<HMIN>_sp<SPONGE>.nc: for every <term>_<band> found (An1..An5, Rn1..Rn3; hp28, bp9_15, hp9):
      <term>_<band>_int  (mode_m, mode_n, window)  ∫∫ term dA over the kept points   [W]
      <term>_<band>_mean (mode_m, mode_n, window)  the same / kept area              [W m-2]
      plus window, t_start, t_end. Σ over mode_m, mode_n = the whole term. A kept point that is NaN in a term
      (none expected) is counted and reported.
=#

# mask of the An / Rn terms: (mask, edge, sponge, shelf) on the rho points, Bool, mask = true where kept
function term_mask(h; sponge = 55, hmin = 200.0, sponge_file = nothing)
    nx, ny = size(h)
    ii = (1:nx) .* ones(Int, 1, ny); jj = ones(Int, nx) .* (1:ny)'
    edge = (ii .== 1) .| (ii .== nx) .| (jj .== 1) .| (jj .== ny)
    sp = sponge_file === nothing ? ((ii .<= sponge) .| (ii .> nx - sponge) .| (jj .<= sponge) .| (jj .> ny - sponge)) :
         NCDataset(d -> d["sponge_wrt"].var[:, :] .> 0, sponge_file)
    size(sp) == size(h) || error("sponge map $(size(sp)) vs grid $(size(h))")
    shelf = h .< hmin
    mask = .!(edge .| sp .| shelf)
    return mask, edge, sp, shelf
end

mask_tag(sponge, hmin) = @sprintf("h%g_sp%d", hmin, sponge)

# step 12 driver: write the mask file and the masked area integrals of all An / Rn term files present
function window_mask_terms(win, mean_root; grid_file, sponge = 55, hmin = 200.0, nmode, sponge_file = nothing,
                           terms = ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"],
                           bands = ["hp28", "bp9_15", "hp9"], windows = 1:win.nwin, t_ref = DateTime(1994, 1, 1), verbose = true)
    h, pm, pn = NCDataset(g -> (Float64.(g["h"].var[:, :]), Float64.(g["pm"].var[:, :]), Float64.(g["pn"].var[:, :])), grid_file)
    dA = 1 ./ (pm .* pn)
    mask, edge, sp, shelf = term_mask(h; sponge, hmin, sponge_file)
    tag = mask_tag(sponge, hmin); od = joinpath(mean_root, "mask"); mkpath(od)
    nx, ny = size(h); Akept = sum(dA[mask])
    verbose && @printf("mask %s: kept %d of %d points (%.0f%% of the area); edge %d, sponge %d, shelf (h < %g m) %d, shelf outside the sponge %d\n",
                       tag, count(mask), nx * ny, 100 * Akept / sum(dA), count(edge), count(sp), hmin, count(shelf), count(shelf .& .!sp))
    fm = joinpath(od, "mask_$tag.nc")
    NCDataset(fm * ".tmp", "c"; attrib = ["title" => "mask of the An / Rn terms (mask_terms.jl): 1 = kept",
                                          "rule" => "dropped: outer edge, " * (sponge_file === nothing ? "$sponge-point sponge on the 4 sides" :
                                                    "sponge_wrt > 0 of $(basename(sponge_file)) ($sponge points, open boundaries)") * ", h < $hmin m",
                                          "sponge_points" => sponge, "hmin" => hmin, "created" => string(now())]) do ds
        defDim(ds, "xi_rho", nx); defDim(ds, "eta_rho", ny)
        defVar(ds, "mask", Int8.(mask), ("xi_rho", "eta_rho"); attrib = ["long_name" => "1 = kept, 0 = edge, sponge or shelf"])
        defVar(ds, "edge", Int8.(edge), ("xi_rho", "eta_rho"); attrib = ["long_name" => "outer row / column"])
        defVar(ds, "sponge", Int8.(sp), ("xi_rho", "eta_rho"); attrib = ["long_name" => sponge_file === nothing ? "within $sponge points of a boundary" : "sponge_wrt > 0"])
        defVar(ds, "shelf", Int8.(shelf), ("xi_rho", "eta_rho"); attrib = ["long_name" => "h < $hmin m"])
        defVar(ds, "h", h, ("xi_rho", "eta_rho"); attrib = ["units" => "m"])
        defVar(ds, "dA", dA, ("xi_rho", "eta_rho"); attrib = ["units" => "m2", "long_name" => "cell area 1/(pm pn)"])
    end
    mv(fm * ".tmp", fm; force = true)
    # masked area integrals of every term file present
    nm = nmode + 1; nw = length(windows); wk = dA .* mask
    out = Dict{String, Array{Float64, 3}}(); bad = Dict{String, Int}()
    t0 = time()
    for t in terms, b in bands
        v = "$(t)_$b"; d = joinpath(mean_root, v)
        isdir(d) || continue
        I = fill(NaN, nm, nm, nw); nbad = 0
        for (iw, w) in enumerate(windows)
            f = window_file(d, v, w, win.t0[w]); isfile(f) || continue
            a = NCDataset(ds -> ds[v].var[:, :, :, :], f)
            size(a, 3) == nm || error("$f: $(size(a, 3)) modes, $nm expected")
            for n in 1:nm, m in 1:nm
                s = 0.0
                @inbounds for j in 1:ny, i in 1:nx
                    mask[i, j] || continue
                    x = a[i, j, m, n]
                    isnan(x) ? (m == 1 && n == 1 && (nbad += 1)) : (s += x * wk[i, j])
                end
                I[m, n, iw] = s
            end
        end
        out[v] = I; bad[v] = nbad
        verbose && @printf("  %-12s Σmn mean over the kept area: %s mW/m2%s  (%.1f min)\n", v,
                           join([@sprintf("%7.3f", 1e3 * sum(I[:, :, k]) / Akept) for k in 1:nw], " "),
                           nbad > 0 ? " ($nbad kept points NaN)" : "", (time() - t0) / 60)
    end
    fs = joinpath(od, "AnRn_area_$tag.nc")
    tunits = "seconds since " * Dates.format(t_ref, "yyyy-mm-dd HH:MM:SS")
    sec(x) = Dates.value(Millisecond(x - t_ref)) / 1000
    own = wave_owner(win)
    NCDataset(fs * ".tmp", "c"; attrib = ["title" => "area integrals of the An / Rn terms over mask_$tag.nc (mask_terms.jl)",
                                          "kept_area_m2" => Akept, "created" => string(now())]) do ds
        defDim(ds, "mode_m", nm); defDim(ds, "mode_n", nm); defDim(ds, "window", nw)
        defVar(ds, "mode_m", Int32.(0:nmode), ("mode_m",)); defVar(ds, "mode_n", Int32.(0:nmode), ("mode_n",))
        defVar(ds, "window", Int32.(collect(windows)), ("window",))
        rs = [findall(==(w), own) for w in windows]
        defVar(ds, "t_start", [sec(win.td.tdate[r[1]]) for r in rs], ("window",); attrib = ["units" => tunits])
        defVar(ds, "t_end", [sec(win.td.tdate[r[end]]) for r in rs], ("window",); attrib = ["units" => tunits])
        for v in sort(collect(keys(out)))
            defVar(ds, v * "_int", out[v], ("mode_m", "mode_n", "window"); attrib = ["units" => "W",
                   "long_name" => "$v integrated over the kept area", "kept_points_nan" => bad[v]])
            defVar(ds, v * "_mean", out[v] ./ Akept, ("mode_m", "mode_n", "window"); attrib = ["units" => "W m-2",
                   "long_name" => "$v mean over the kept area"])
        end
    end
    mv(fs * ".tmp", fs; force = true)
    verbose && println("wrote $fm\n      $fs")
    return fm, fs
end
