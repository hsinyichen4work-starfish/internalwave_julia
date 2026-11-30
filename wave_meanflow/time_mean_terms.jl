#= time_mean_terms.jl
Step 13 of wave_mean_flow.jl: time mean of the An / Rn energy terms over the windows TMEAN_WINDOWS (default 2..nwin-1:
windows 2-9 of the 10; windows 1 and 10 are dropped because the band filters of steps 5-6 (Butterworth filtfilt over
the 30-day span) are not clean near the ends of the span).

Every window has the same number of records (72), so the time mean is the plain mean of the window means.

Output, folder mean_root/tmean/:
  <term>_<band>_tmean_win<a>-<b>.nc: <term>_<band> (xi_rho, eta_rho, mode_m, mode_n) [W m-2], the mean map, not masked
      (apply mask/mask_h200_sp55.nc when it is read; edges NaN as in the window files), plus t_start, t_end, nwin
  AnRn_area_tmean_win<a>-<b>_<mask tag>.nc: from step 12's mask/AnRn_area_<mask tag>.nc, for every <term>_<band>:
      <term>_<band>_int, _mean     (mode_m, mode_n)  time mean of the masked area integral [W] / area mean [W m-2]
      <term>_<band>_mean_std       (mode_m, mode_n)  standard deviation of the area mean between the windows
      <term>_<band>_total_mean, _total_std (one)     the same for Σ over mode_m, mode_n (the whole term)
  The area integral of the mean map over the mask equals the mean of the window area integrals (both linear).
Done outputs are skipped (they are only written once complete, .tmp renamed).
=#

tmean_tag(windows) = @sprintf("win%02d-%02d", first(windows), last(windows))

# step 13 driver
function time_mean_terms(win, mean_root; windows = 2:win.nwin-1, nmode,
                         terms = ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"], bands = ["hp28", "bp9_15", "hp9"],
                         mask_tag = "h200_sp55", t_ref = DateTime(1994, 1, 1), verbose = true)
    windows = collect(windows); tg = tmean_tag(windows); od = joinpath(mean_root, "tmean"); mkpath(od)
    tunits = "seconds since " * Dates.format(t_ref, "yyyy-mm-dd HH:MM:SS")
    nm = nmode + 1; t0 = time(); files = String[]
    verbose && println("time mean over windows $(join(windows, ", ")) -> $od")
    # (1) mean maps
    for t in terms, b in bands
        v = "$(t)_$b"; d = joinpath(mean_root, v); isdir(d) || continue
        fo = joinpath(od, "$(v)_tmean_$tg.nc"); push!(files, fo)
        isfile(fo) && (verbose && println("  $v: done"); continue)
        fw = [window_file(d, v, w, win.t0[w]) for w in windows]
        miss = filter(!isfile, fw); isempty(miss) || error("$v: missing $(join(basename.(miss), ", "))")
        acc = nothing; ts = te = 0.0; nrec = Int32[]
        for (k, f) in enumerate(fw)
            a, r, s, e = NCDataset(ds -> (ds[v].var[:, :, :, :], ds["nrec"][1], ds["t_start"].var[1], ds["t_end"].var[1]), f)
            size(a, 3) == nm || error("$f: $(size(a, 3)) modes, $nm expected")
            acc === nothing ? (acc = Float64.(a)) : (acc .+= a)
            push!(nrec, r); k == 1 && (ts = s); te = e
        end
        all(==(nrec[1]), nrec) || @warn "$v: windows with different record counts $nrec (plain mean used)"
        acc ./= length(fw)
        NCDataset(fo * ".tmp", "c"; attrib = ["title" => "$v: time mean of the window means (time_mean_terms.jl)",
                                              "windows" => join(windows, ","), "records_per_window" => Int(nrec[1]),
                                              "note" => "not masked; apply mask/mask_$mask_tag.nc", "created" => string(now())]) do ds
            defDim(ds, "xi_rho", size(acc, 1)); defDim(ds, "eta_rho", size(acc, 2))
            defDim(ds, "mode_m", nm); defDim(ds, "mode_n", nm); defDim(ds, "one", 1)
            defVar(ds, v, Float32.(acc), ("xi_rho", "eta_rho", "mode_m", "mode_n"); attrib = ["units" => "W m-2",
                   "long_name" => "$v, mean over windows $(first(windows))-$(last(windows))"])
            defVar(ds, "mode_m", Int32.(0:nmode), ("mode_m",)); defVar(ds, "mode_n", Int32.(0:nmode), ("mode_n",))
            defVar(ds, "t_start", [ts], ("one",); attrib = ["units" => tunits])
            defVar(ds, "t_end", [te], ("one",); attrib = ["units" => tunits])
            defVar(ds, "nwin", Int32[length(windows)], ("one",))
        end
        mv(fo * ".tmp", fo; force = true)
        verbose && @printf("  %-12s mean map written (%.1f min)\n", v, (time() - t0) / 60)
    end
    # (2) time mean of the masked area integrals of step 12
    fa = joinpath(mean_root, "mask", "AnRn_area_$mask_tag.nc")
    if !isfile(fa)
        @warn "no $fa (step 12): masked area means not averaged"
        return files
    end
    fs = joinpath(od, "AnRn_area_tmean_$(tg)_$mask_tag.nc"); push!(files, fs)
    NCDataset(fa) do da
        wk = Int.(da["window"][:]); iw = [findfirst(==(w), wk) for w in windows]
        any(isnothing, iw) && error("$fa: windows $(windows[isnothing.(iw)]) missing")
        vs = sort([replace(k, "_int" => "") for k in keys(da) if endswith(k, "_int")])
        NCDataset(fs * ".tmp", "c"; attrib = ["title" => "time mean over windows $(join(windows, ",")) of $(basename(fa))",
                                              "kept_area_m2" => da.attrib["kept_area_m2"], "created" => string(now())]) do ds
            defDim(ds, "mode_m", nm); defDim(ds, "mode_n", nm); defDim(ds, "one", 1)
            defVar(ds, "mode_m", Int32.(0:nmode), ("mode_m",)); defVar(ds, "mode_n", Int32.(0:nmode), ("mode_n",))
            verbose && println("  masked area mean ($mask_tag), Σmn, mW/m2:   time mean ± std between windows")
            for v in vs
                I = da[v * "_int"][:, :, iw]; M = da[v * "_mean"][:, :, iw]
                tot = [sum(M[:, :, k]) for k in 1:length(iw)]
                defVar(ds, v * "_int", dropdims(mean(I, dims = 3), dims = 3), ("mode_m", "mode_n"); attrib = ["units" => "W"])
                defVar(ds, v * "_mean", dropdims(mean(M, dims = 3), dims = 3), ("mode_m", "mode_n"); attrib = ["units" => "W m-2"])
                defVar(ds, v * "_mean_std", dropdims(std(M, dims = 3), dims = 3), ("mode_m", "mode_n"); attrib = ["units" => "W m-2",
                       "long_name" => "std of the window area means"])
                defVar(ds, v * "_total_mean", [mean(tot)], ("one",); attrib = ["units" => "W m-2", "long_name" => "sum over mode_m, mode_n"])
                defVar(ds, v * "_total_std", [std(tot)], ("one",); attrib = ["units" => "W m-2"])
                verbose && @printf("    %-12s %8.3f ± %6.3f\n", v, 1e3 * mean(tot), 1e3 * std(tot))
            end
        end
    end
    mv(fs * ".tmp", fs; force = true)
    verbose && println("wrote $fs")
    return files
end
