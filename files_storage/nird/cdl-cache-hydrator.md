---
orphan: true
---

(nird-cdl-cache-hydrator)=

#  Using CDL datasets on HPCs (CDL cache hydrator)

The CDL service allows users to store datasets to be shared within and across projects on NIRD as a centralized repository. 

The CDL Cache Hydrator functionality in CDL maintains a local cache of datasets on the HPC system's local filesystem by pulling the needed datasets from NIRD through S3. Cached data can be rehydrated at any time. Also, the service is envisioned so that data not being accessed for the set retention time will be automatically evicted from the cache.

```{admonition} At a glance
:class: note

- **What it does:** copies your input data from NIRD to `/cluster/cache/<service>/` on the HPC system.
- **How you use it:** put a small request file (`.conf`) in `/cluster/cache/conf/`.
- **What you get:** a **read-only** copy of the data for your jobs.
- **How long it stays:** until nobody has used it (access) for **45 days(currently)**. You can refresh the `cache` again at any time.
- **Before you can use it:** the CDL Project Leader must request to enable the cache hydrator for the HPC system you use.
- **Please:** request only what you need. The cache is shared with everyone on the system.
```

## How it works 

1. The master copy of the data is kept on NIRD through the NIRD CDL Service and exposed through the S3 bucket.
2. You place a request file (`.conf`) in `/cluster/cache/conf/` on the HPC system.
3. The hydrator reads your request, copies the data from NIRD over S3, and saves it in
   `/cluster/cache/<service>/`.
4. Your jobs read the data from there. The cache is **read-only**.
5. Data that nobody has used for **45 days** is removed from the cache. The master copy on NIRD
   is not affected, and you can request the data again at any time.
6. PI and designated data manger have write access to manage the master copy on NIRD. 

(cdl-hydrator-setup)=

## For Project Leaders: enable the hydrator

The hydrator is **not** turned on automatically. As the Project Leader of a CDL project, you decide
which data can be cached and where. Specify the S3 bucket and access policy and HPC systems where the hydrator should be available during the allocation process or contact the support afterwards with following information.

1. **Your CDL project**, for example `NS16003B`.
2. **The S3 bucket to cache.** Request an S3 bucket for your CDL project, named
   `cdl-nsxxxxb-<bucketname>` (lowercase), for example `cdl-ns16003b-wrf`.
   The hydrator can only copy data that is in an S3 bucket.
3. **The HPC systems** where the data should be available: Olivia, Betzy and/or Saga.

When the setup is done, the folder `/cluster/cache/<service>/` appears on each system you asked for.

### CDL project registered on NIRD
Each CDL project has its master copy on NIRD Data Lake which is accessible via both POSIX and S3 protocols (NFS access is also available).

These projects are called with the following naming format `NSxxxxB` (e.g. NS16003B). Each project is available read-only to any POSIX user having access to NIRD and users having access to the S3 endpoint on NIRD, https://s3.nird.sigma2.no.

Each CDL project has a curresponding S3 bucket following the naming format `cdl-nsxxxxb-service`, e.g. `cdl-ns16003b-wrf`. Note that the bucket name uses lowercase and the project name must match exactly even though it is in lowercase. 

(cdl-hydrator-quick-start)=

## For users: get your data in 6 steps

**Step 1. Check that the hydrator is enabled on your system.**

```console
$ ls /cluster/cache/<service>
```

If you don't see your bucket name/service name (for example `wrf`), the hydrator isn't enabled on this system.
Request the CDL Project Leader to enable it {ref}`cdl-hydrator-setup` .

**Step 2. Copy the template.**

```console
$ cp /cluster/cache/conf/00-cdl-hydrator.template ~/<servicename>-<username>-<nnn>.conf
```

**Step 3. Edit the file** to say which data you need. See {ref}`cdl-hydrator-request-file`.

**Step 4. Send the request** by copying the file into the request folder.

```console
$ cp ~/wrf-nn9999k-case01.conf /cluster/cache/conf/
```

**Step 5. Check that the data has arrived** before you submit your job.

Eg: 

```console
$ cat /cluster/cache/conf/<servicename>-<username>-<nnn>.json   # status and log
$ ls /cluster/cache/<servicename>/          # the data itself
```
When the hydrator has finished, it renames your request file to show the result:
The hydrator renames your request file to show how far it has come. For example, `wrf-nn9999k-case01.conf` becomes `wrf-nn9999k-case01.done`.

(cdl-conf-file-ending)=

### What the file ending means 

| File ending | What it means |
|---|---|
| `.conf` | Waiting to be picked up. |
| `.queued` / `.sync` | Scheduled / copying. Check again later. |
| `.done` | All data was copied. |
| `.partial` | Some files were copied, but others were not found on NIRD under the CDL project. The `.json` file lists the missing files. |
| `.failed` | The request failed, or the request file was refused. The `.json` file says why. |
| `.aborted` | You stopped the request. See {ref}`cdl-hydrator-abort`. |

Only start your job when the request has ended as **`.done`**. With `.partial` or `.failed`, files your job needs are missing.
Every finished request also gets a `.json` file. Its `status` is `SUCCESS`, `PARTIAL`, `FAILED`, `ABORTED` or `DRY_RUN`, and its `error` line says what went wrong.

**Step 6. Run your job** using the cached data. Use the cache path correctly in your job script.

The cache is managed automatically by the cdl_cache_cleanup process, which evicts data that has not been accessed within the current retention period

### Storing results

When the job completes, copy or stage your results to the appropriate project storage. The recommended destination is uour project area on NIRD Data Peak or NIRD Data Lake.

(cdl-hydrator-request-file)=

## Writing a request file

### Name it correctly

Config file names must follow a strict convention or the hydrator will silently ignore them:
- The name **must** start with the CDL service name, (for example `wrf` or `noresm`),
- This **must** be followed by a descriptive identifier such as your project name, or  username, or optionally  sync job number.
- The file **must** end with the `.conf` extension. Files with any other extension will be ignored.

* **Correct:** `wrf-case-01.conf` or `noresm-username-dataname.conf`
* **Incorrect:** `my-data.conf` or `wrf-project-01.txt` - the CDL Hydrator will ignore these files

### Choose what to cache

You can ask for a **whole folder** or for **specific files**. Use one of these options in each request
file, not both.

#### Option A: a whole folder

Use this when you need everything in one folder. Subfolders are included.

Example Config (`wrf-case-01.conf`):
```ini
[SYNC]
s3_endpoint = s3://open-data-bucket/
target_path = /2026/march/observations/*
# Optional tuning parameters:
nr_workers = 32
log_level = info
```
A TOML template file, called `00-cdl-hydrator.template` is created `/cluster/cache/conf/` for convenience. 

The data keeps its folder structure, so it ends up in `/cluster/cache/wrf/2026/march/observations/`.

#### Option B: a few specific files

For experiments needing a defined set of files, spread across different directories, where pulling whole trees would be wasteful. In such case, the specific file path can be specified as follows in the `conf` file, as shown in the example below. In this case `conf` file must contain a [FILES] section.

Example Config (`wrf-case-02.conf`):

```ini
[SYNC]
s3_endpoint = s3://open-data-bucket/
# Optional tuning parameters:
nr_workers = 32
log_level = info

[FILES]
paths =
    geog/topo_30s/const_2t.dat
    wps/2026/03/met_em.d01.2026-03-01_00.nc
```
When 100+ files, the recommended way is to create plain text file containing the file path and use that in the `conf` to pull the data.

Example Config (`wrf-case-03.conf`):

```ini
[SYNC]
s3_endpoint = s3://open-data-bucket/
# Optional tuning parameters:
nr_workers = 32
log_level = info

[FILES]
manifest = /cluster/projects/nn9999k/case-01.filelist
```
`manifest` must be in absolute path. The filelist `case-01.filelist` is the plain text, one object key per line, relative to s3_bucket. Blank lines and `#` comments are ignored.
An example line in  `case-01.filelist` is given below.

> geog/topo_30s/const_2t.dat

#### Field reference:

- s3_endpoint (required): The URL of the CDL project S3 bucket. 
- target_path (required for Mode 1): The path to synchronise. Glob patterns are supported (e.g. * matches all files in that directory).
- nr_workers (optional): Number of parallel download workers. Default is 32. Increase for large datasets to speed up the transfer. We do not advise exceeding 128 parallel workers as it may impact the performance on the HPC storage system.
- log_level (optional): Logging verbosity. Accepted values: info, warning, error. Default is info.

### Verifying cached data

After placing a config file in `/cluster/cache/conf`, the hydrator will detect it and begin downloading the requested data. To confirm that data has been successfully cached before submitting your job:
- Check the cache directory directly ls /cluster/cache/<service>/
- You can check the `<your-config.filename>.json` file with log info

## Using cached data in your job

Read input from the cache. Write output to scratch. Eg: below : 

```bash
#!/bin/bash
#SBATCH --account=nn9999k
#SBATCH --job-name=wrf-case01
#SBATCH --time=12:00:00

INPUT=/cluster/cache/wrf/2026/march/observations   # read-only cache
OUTPUT=/cluster/work/projects/nn9999k/wrf-case01   # scratch  storage

mkdir -p "$OUTPUT"
# ... run your model, reading from $INPUT and writing to $OUTPUT ...
```

When the job is done, copy any results you want to keep to your project storage, for example
[NIRD Data Peak](nird_dp.md).

(cdl-hydrator-abort)=

## Stopping a request (abort)

You can stop a request you sent, for example if you asked for the wrong data or no longer need it.

### How to stop a request

Create an empty file in the request folder with the **same name** as your request, but ending in `.abort`. For example, to stop `wrf-nn9999k-case01.conf`:

```console
$ touch /cluster/cache/conf/wrf-nn9999k-case01.abort
```

Then check that the request has stopped:

```console
$ ls /cluster/cache/conf/wrf-nn9999k-case01.*
$ cat /cluster/cache/conf/wrf-nn9999k-case01.json
```

The request file now ends in `.aborted`, and the `.json` file shows the status `ABORTED`.

### What happens when you stop a request

- **A request that has not started yet** is cancelled at once. Nothing is copied.
- **A request that is copying** stops within a few seconds.
- **Files copied before the stop** stay in the cache.
- **The `.abort` file** is removed by the hydrator when it is done with it.

```{important}
You can only stop your own requests. An `.abort` file for someone else's request is ignored and removed.
```

(cdl-hydrator-fair-use)=

## Please use the cache fairly

The cache is on a disk that **everyone** on the HPC system shares. Very large or repeated requests fill
it up and slow it down for all users.

| ✅ Please do | ❌ Please don't |
|---|---|
| Ask only for the folders or files your jobs need | Cache the whole bucket "just in case" |
| Check whether the data is already cached first | Send the same request again and again |
| Send requests **before** you submit jobs | Put requests inside job scripts |
| Keep `nr_workers` low | Use the cache as scratch or general storage |


## When the data on NIRD changes

**Updating the data on CDL**: The project leader and any designated member can add data and manage the data in the CDL project. All other NIRD users have read-only access either through file storage access or object storage access. 
The master copy can be updated either using regular POSIX commands on the NIRD login nodes (`login.nird.sigma2.no`) via SSH access, or using S3 account with read-write role, from the same `https://s3.nird.sigma2.no` endpoint.

**Getting the new version into the cache.** The cache does **not** update itself. To fetch the new
version, copy your `.conf` file into `/cluster/cache/conf/` again, or create a new one.

## Frequently asked questions

### Getting started

Q: What is the difference between CDL and the cache?

- The NIRD Central Data Library (CDL) service is a central storage resource and data management system on NIRD, maintaining the master copy of the dataset(s) that is preserved and managed. The cache provides a temporary local copy on an HPC system, created solely to allow jobs to read data more quickly.

2. Who can turn on the hydrator?

- System admin enables the hydrator following the request of the Project Leader of the CDL project. They request an S3 bucket and choose which HPC systems
get the cache.

3. Which HPC systems support it?

- Olivia, Betzy and Saga. For each bucket, the cache is only available on the systems the Project Leader
asked for. Run `ls /cluster/cache/` to check.

4. Do I have to be a member of the CDL project?

- No. When the hydrator is enabled on a system, all users of that system can read the cached data and
request data from the bucket.

5. Do I need an S3 account to use the cache?

- No. The hydrator fetches the data for you. You only work with files on the HPC system.

6. Where do I find a template for my request file?

- Ready-made templates are in the request folder. List them with:

  ```console
  $ ls /cluster/cache/conf/*.template
  ```

 - `00-cdl-hydrator.template` is for a whole folder (Option A). If they are installed on your system, `00-cdl-hydrator_file.template` is for a few specific files and `00-cdl-hydrator_filelist.template` is for a file list (Option B).

 - Copy the template to your home folder with a correct request name, then edit it with correct naming convention and move under the request folder `/cluster/cache/conf`. Always change `s3_bucket` and `target_path` /`FILES` to your own values. The hydrator ignores files ending in `.template`, so a template in the request folder is never run by mistake. Use the optional features whenever needed. 

### Requesting data

7. How long does it take before my data is ready?

It depends on how much data you ask for. Small requests are usually quick, large ones take longer. 
When the hydrator has finished, it renames your request file to show the result:

- See {ref}`cdl-conf-file-ending` for an explanation of the rename suffix. Check the `.json` log file to see details.

8. Can I ask for the whole bucket?

- Only if your jobs really need all of it. Large requests affect everyone on the system.
Ask for specific folders or files instead.

9. Someone else already requested the same data. Do I need to request it too?

- No. If the data is already in `/cluster/cache/<servicename>/`, you can use it right away.

10. My request file is ignored. Why?

- Most likely the name is wrong. Check the naming convention. 

11. What should I set `nr_workers` to?

- Leave it at the default (`32`) for small requests. For large transfers, a moderate value like `64`
is usually enough. We do not advise exceeding 128 parallel workers as it may impact the performance on the HPC storage system.

### Using and keeping data

12. Can I write to the cache?

- No. It is read-only. Write your results to your own NIRD CDL area. Only PI and designated data manger have write access to manage the master copy. 

13. What happens after 45 days?

- Data that nobody has used for 45 days is removed from the cache. The master copy on NIRD is not
affected, and you can request the data again at any time. Please note that the current retention time is 45 days, it can change in the future. 

14. The data on NIRD was updated. Do I get the new version automatically?

- No. Copy your `.conf` file into `/cluster/cache/conf/` again, or create a new one.

15. Some of my data is already in the cache but has not been used for a while. Can it be removed while my job runs?

- Yes, if nobody has used it for 45 days (the current retention time). Sending a request again does not help on its own, because files already in the cache are not copied again and keep their old access time. Add `refresh = true` to the `[SYNC]` section: the hydrator then resets the access time of all files in the request, including those already in the cache. Wait until the request has ended as `.done` before you submit your job.

16. Should I delete my request file after it is finished caching?

- Yes. Delete it from `/cluster/cache/conf/` when you no longer need it, to keep the shared folder tidy.

17. Can I stop someone else's request?

- No. Only the user who sent a request can stop it. An `.abort` file for someone else's request is ignored and removed.

### Getting help

18. Who do I contact if something goes wrong?

- Contact [support](../../getting_help/support_line.md). Include the name of your request file and the
contents of its `.json` file.


## CDL caching diagram

![CDL data caching on hpc pipeline](img/cdl-workflow-hydrator-pipeline.png)
