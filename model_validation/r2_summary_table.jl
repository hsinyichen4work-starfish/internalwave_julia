# r2_summary_table.jl
#
# One r² table per variable (temp, speed): columns = models (GLORYS, HYCOM, NCOM, ROMS G, ROMS H, ROMS HD),
# rows = comparison, from the tables the other scripts already wrote (nothing is recomputed here):
#   surface map, ref GLORYS / HYCOM   model_comp_quantification.jl  similarity_all_bins.csv            (per window)
#   French mooring vs obs             mooring_comp_meanflow.jl      skill/french_skill.csv  lp28h, 200 m
#     (speed table: also the 28 h low-passed EKE, 200 m)
#   transect 0–300 m, ref GLORYS / HYCOM  model_comp_quantification.jl  transect_similarity_all_bins.csv (per window)
#   Hovmöller surface / 100 m / 200 m, ref GLORYS / HYCOM  mooring_hovmoller_models.jl  skill/hovskill_similarity.csv
#     (2022-08-24..11-28)
# French mooring and Hovmöller cover the whole period, so they are the same in every window's figure.
# Figures: one with the mean r² over the 6 half-month windows, and one per half-month window.
#
#   julia --project=. model_validation/r2_summary_table.jl

using CairoMakie, DelimitedFiles, Statistics
CairoMakie.activate!()
include("/home/hsinyi/Documents/Julia/function/fig_setup.jl")   # figkw, figsave

quant_path = "/home/hsinyi/figure/20261129_model_comp_quant"
french_csv = "/home/hsinyi/figure/20261027_meanflow_comp/1129_detide/skill/french_skill.csv"
hov_csv    = "/home/hsinyi/figure/20261202_model_comp_hov/skill/hovskill_similarity.csv"
out_path   = joinpath(quant_path, "r2_table")

# column order; each model's name in the four tables
cols = [(short = "GLORYS",  quant = "CMEMS",                         french = "glorys",          hov = "GLORYS"),
        (short = "HYCOM",   quant = "HYCOM",                         french = "hycom",           hov = "HYCOM"),
        (short = "NCOM",    quant = "NCOM",                          french = "ncom2700",        hov = "NCOM 2700m"),
        (short = "ROMS G",  quant = "design_1116_cmems_2700",        french = "roms_glorys",     hov = "ROMS 2700m (GLORYS parent)"),
        (short = "ROMS H",  quant = "design_1113_hycom_2700",        french = "roms_hycom",      hov = "ROMS 2700m (HYCOM parent)"),
        (short = "ROMS HD", quant = "design_1124_hycom_detide_2700", french = "roms_hycom_tide", hov = "ROMS 2700m (HYCOM detide)")]
refs = [(short = "GLORYS", quant = "CMEMS", hov = "GLORYS"), (short = "HYCOM", quant = "HYCOM", hov = "HYCOM")]
half_bins = ["09-01–15", "09-16–30", "10-01–15", "10-16–31", "11-01–15", "11-16–30"]
vars = [(v = "temp", label = "temperature"), (v = "speed", label = "speed")]

# CSV -> vector of Dict(column name => string)
function read_table(f)
    A, h = readdlm(f, ',', String; header = true)
    [Dict(String(h[j]) => A[i, j] for j in axes(A, 2)) for i in axes(A, 1)]
end
num(s) = parse(Float64, s)

map_t, tran_t, fr_t, hov_t = read_table.((joinpath(quant_path, "similarity_all_bins.csv"),
                                         joinpath(quant_path, "transect_similarity_all_bins.csv"), french_csv, hov_csv))

# r of one model vs one reference, NaN for the reference itself or a missing row
function pick_r(t, conds)
    rows = filter(d -> all(d[k] == v for (k, v) in conds), t)
    length(rows) > 1 && error("more than one row for $conds")
    isempty(rows) ? NaN : num(rows[1]["r"])
end
map_r2(v, bin, ref, c)  = c.quant == ref.quant ? NaN : pick_r(map_t, ("var" => v, "bin" => bin, "reference" => ref.quant, "model" => c.quant))^2
tran_r2(v, bin, ref, c) = c.quant == ref.quant ? NaN :
    pick_r(tran_t, ("layer" => "0-300m", "var" => v, "bin" => bin, "reference" => ref.quant, "model" => c.quant))^2
hov_r2(v, dep, ref, c) = c.hov == ref.hov ? NaN :
    pick_r(hov_t, ("depth" => dep, "var" => v, "reference" => ref.hov, "model" => c.hov))^2
french_depth = "200.0"
function french_r2(v, c)
    r2 = [num(d["r2"]) for d in fr_t if d["filter"] == "lp28h" && d["var"] == v && d["model"] == c.french &&
                                         d["depth_m"] == french_depth]
    length(r2) == 1 || error("French $v $(c.french) $(french_depth) m: $(length(r2)) rows, expected 1")
    r2[1]
end

# groups of rows of one table: each group a vector of (label, r² per column), white lines between the groups;
# `binfun(f)` gives the window value (one bin or the mean over all)
function table_groups(v, binfun)
    groups = Vector{Vector{Tuple{String, Vector{Float64}}}}()
    push!(groups, [("surface map\nref $(ref.short)", [binfun(b -> map_r2(v, b, ref, c)) for c in cols]) for ref in refs])
    fr = [("French mooring\n$v vs obs\n(lp28h, 200 m)", [french_r2(v, c) for c in cols])]
    v == "speed" && push!(fr, ("French mooring\nEKE vs obs\n(lp28h, 200 m)", [french_r2("EKE", c) for c in cols]))
    push!(groups, fr)
    push!(groups, [("transect 0–300 m\nref $(ref.short)", [binfun(b -> tran_r2(v, b, ref, c)) for c in cols]) for ref in refs])
    for (dep, dlab) in (("surf", "surface"), ("100m", "100 m"), ("200m", "200 m"))
        push!(groups, [("Hovmöller $dlab\nref $(ref.short)", [hov_r2(v, dep, ref, c) for c in cols]) for ref in refs])
    end
    groups
end

function plot_table(groups, title, fname; note)
    rows = reduce(vcat, groups)
    M = reduce(vcat, permutedims.(last.(rows)))            # (row, column)
    nr, nc = size(M)
    fig = Figure(; figkw(18, 1.25 * nr + 2.6)..., figure_padding = (4, 8, 4, 4))
    ax = Axis(fig[1, 1]; yreversed = true, xaxisposition = :top,
              xticks = (1:nc, [c.short for c in cols]), xticklabelsize = 9, xticklabelfont = :bold,
              yticks = (1:nr, first.(rows)), yticklabelsize = 8)
    hidespines!(ax)
    hm = heatmap!(ax, 1:nc, 1:nr, M'; colormap = :viridis, colorrange = (0, 1), nan_color = :grey90)
    for i in 1:nr, j in 1:nc
        x = M[i, j]
        text!(ax, j, i; text = isnan(x) ? "—" : string(round(x, digits = 2)), align = (:center, :center),
              fontsize = 9, color = isnan(x) || x > 0.5 ? :black : :white)
    end
    hlines!(ax, cumsum(length.(groups))[1:end-1] .+ 0.5; color = :white, linewidth = 3)   # between the groups
    Colorbar(fig[1, 2], hm; label = "r²", width = 8)
    Label(fig[0, :], title, fontsize = 10, tellwidth = false)
    Label(fig[2, :], "surface map and transect: $note\n" *
          "French mooring: 28 h low-pass, 200 m, daily bins, whole record (08-24 to 11-30)\n" *
          "Hovmöller: M1 → CPIES7 at the surface, 100 m and 200 m, 28 h low-pass, 2022-08-24 to 11-28;  — : the reference itself",
          fontsize = 7, halign = :left, justification = :left, tellwidth = false)
    mkpath(dirname(fname)); figsave(fname, fig)
    println("saved $fname")
end
# averaging periods: (file tag, title text, half-month windows averaged)
periods = [("mean6_sep-nov", "Sep–Nov, mean over 6 half-month windows", half_bins),
           ("mean4_sep-oct", "Sep–Oct, mean over 4 half-month windows", half_bins[1:4]),
           ("mean2_sep",     "Sep, mean over 2 half-month windows",     half_bins[1:2])]

for (; v, label) in vars
    for (tag, txt, bs) in periods
        plot_table(table_groups(v, f -> mean(f.(bs))), "r² of the model $label, $txt",
                   joinpath(out_path, "r2_table_$(v)_$(tag).png");
                   note = "mean of r² over the $(length(bs)) half-month windows $(join(bs, ", "))")
    end
    for b in half_bins
        plot_table(table_groups(v, f -> f(b)), "r² of the model $label, window $b",
                   joinpath(out_path, "r2_table_$(v)_$(b).png"); note = "half-month window $b")
    end
end
