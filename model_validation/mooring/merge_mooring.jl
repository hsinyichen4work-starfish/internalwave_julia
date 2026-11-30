using NCDatasets

run = get(ENV, "MM_RUN", "design_1116_cmems_2700")      # MM_RUN=<run folder> julia --project=. model_validation/mooring/merge_mooring.jl
src_dir = "/expanse/lustre/projects/uso102/hchen54/$run/after_joint"
out_dir = "/expanse/lustre/projects/uso102/hchen54/$run/mooring_merged"
mkpath(out_dir)

files = filter(f -> endswith(f, ".nc"), readdir(src_dir))
instruments = unique(first.(split.(files, '.')))
filter!(!=("ocean"), instruments)   # ocean.*.nc are empty (0 time records)
# skip ROMS model output (roms_dia, roms_his, roms_avg, roms_rst, roms_ext, roms_rnd, *_bry, ...); only merge mooring/station files
filter!(inst -> !occursin(r"(^|_)(dia|his|avg|rst|bry|ext|rnd)$", inst), instruments)

for inst in instruments
    # the timestamp in the name is yyyymmddHHMMSS, so sorting by name == sorting by time
    fnames = sort(joinpath.(src_dir, filter(f -> startswith(f, inst * "."), files)))
    outfile = joinpath(out_dir, inst * ".nc")
    # skip instruments finished by an earlier run (unfinished ones only exist as .tmp)
    isfile(outfile) && (println(inst, ": already done, skipping"); continue)
    tmpfile = outfile * ".tmp"

    NCDataset(fnames; aggdim = "time") do src
        t = src["ocean_time"][:]
        @assert issorted(t) && allunique(t) "$inst: ocean_time is not strictly increasing"

        NCDataset(tmpfile, "c") do dst
            for name in keys(src)
                v = src[name]
                attrib = Dict(v.attrib)
                # the source files say "Time since 2000", but the values are seconds since 1994-01-01
                name == "ocean_time" && (attrib["long_name"] = "Time since 1994/01/01")
                defVar(dst, name, Array(v), dimnames(v); attrib = attrib)
            end
            dst.attrib["source_files"] = join(basename.(fnames), ", ")
        end
        mv(tmpfile, outfile; force = true)
        println(inst, ": ", length(fnames), " files, ", length(t), " records -> ", outfile)
    end
    GC.gc()   # free this instrument's arrays before opening the next batch of files
end
