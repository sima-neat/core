#include "security/model_archive_security_test_utils.h"
#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "test_main.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using simaai::neat::internal::ModelArchiveErrorClass;
using simaai::neat::internal::ModelArchiveLoader;
using simaai::neat::internal::ModelArchiveLoaderOptions;
namespace error_codes = simaai::neat::error_codes;

void run_security_case(const std::string& id, const std::string& rel_fixture_path,
                       ModelArchiveErrorClass expected,
                       const ModelArchiveLoaderOptions* opt = nullptr) {
  try {
    if (opt != nullptr) {
      sima_test::model_archive_security::require_fixture_inspect_and_extract_error(rel_fixture_path,
                                                                                   expected, *opt);
    } else {
      sima_test::model_archive_security::require_fixture_inspect_and_extract_error(rel_fixture_path,
                                                                                   expected);
    }
  } catch (const std::exception& e) {
    throw std::runtime_error("SEC_CASE=" + id + " " + e.what());
  }
}

void write_empty_file(const std::filesystem::path& path) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary);
  out << "not an archive";
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<std::string> package_file_set(const std::filesystem::path& package_root) {
  namespace fs = std::filesystem;
  std::vector<std::string> files;
  for (const auto& it : fs::recursive_directory_iterator(package_root)) {
    if (it.is_regular_file())
      files.push_back(fs::relative(it.path(), package_root).generic_string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

// Extracts `fixture`, swapping `replacement` over it after validation, before the first write.
std::string extract_with_archive_swapped_mid_load(const std::string& fixture_rel,
                                                  const std::string& replacement_rel,
                                                  const std::string& scratch_tag) {
  namespace fs = std::filesystem;
  const fs::path scratch = fs::path(sima_test::make_temp_dir(scratch_tag)) / "swapped.tar.gz";
  fs::copy_file(sima_test::model_archive_fixture_path(fixture_rel), scratch);

  const std::string out_root = sima_test::make_temp_dir(scratch_tag + "_out");
  const auto extracted = ModelArchiveLoader::extract(
      scratch.string(),
      [&](const simaai::neat::internal::ModelArchiveManifest&) {
        fs::copy_file(sima_test::model_archive_fixture_path(replacement_rel), scratch,
                      fs::copy_options::overwrite_existing);
        return out_root;
      },
      ModelArchiveLoaderOptions{});
  return extracted.package_root;
}

// What the customer sees: the code and message of Model(path), not the loader's error class.
void require_model_refused(const std::string& id, const std::string& archive, const char* code,
                           const std::string& what_fragment) {
  try {
    require_neat_error([&]() { simaai::neat::Model model(archive); }, code, what_fragment);
  } catch (const std::exception& e) {
    throw std::runtime_error("SEC_CASE=" + id + " " + e.what());
  }
}

// A strict archive that Model loads with default options; the rows below change one thing.
sima_test::ModelArchiveFixture make_loadable_fixture(const std::string& tag,
                                                     bool include_model_binary = true) {
  return sima_test::make_strict_model_archive_fixture(
      tag,
      {{"etc/pipeline_sequence.json", R"json({"pipelines": [{"sequence": [
  {"sequence_id": 1, "name": "preproc_0", "pluginId": "processcvu",
   "configPath": "0_preproc.json", "processor": "CVU", "kernel": "preproc", "input": "decoder"},
  {"sequence_id": 2, "name": "mla_0", "pluginId": "processmla",
   "configPath": "0_process_mla.json", "processor": "MLA", "kernel": "infer",
   "input": "preproc_0"}]}]})json"},
       {"etc/0_preproc.json", R"json({"node_name": "preproc_0", "input_width": 1280,
  "input_height": 720, "input_img_type": "RGB", "output_width": 640, "output_height": 640,
  "output_img_type": "RGB"})json"},
       {"etc/0_process_mla.json", R"json({"node_name": "mla_0",
  "input_buffers": [{"name": "preproc_0"}], "data_type": ["INT8"], "output_width": [80],
  "output_height": [80], "output_depth": [6]})json"}},
      include_model_binary);
}

// Archives the fixture tree again under a new name; `extra` adds tar operands after it.
std::string archive_tree(const sima_test::ModelArchiveFixture& fixture, const std::string& name,
                         const std::string& extra = {}) {
  const std::string tar = fixture.root_dir + "_" + name + ".tar.gz";
  const std::string cmd = "tar -czf " + sima_test::model_archive_shell_quote(tar) + " -C " +
                          sima_test::model_archive_shell_quote(fixture.root_dir) + " ." + extra;
  require(std::system(cmd.c_str()) == 0, "failed to create archive " + tar);
  return tar;
}

// Lists the archive as Model(path) does, which skips file types the loader would refuse.
std::vector<simaai::neat::internal::ModelArchiveEntry> list_entries(const std::string& archive) {
  ModelArchiveLoaderOptions opt;
  opt.reject_unsupported_file_types = false;
  return ModelArchiveLoader::inspect(archive, opt).entries;
}

std::size_t entry_count(const std::string& archive) {
  return list_entries(archive).size();
}

std::uint64_t json_bytes(const std::string& archive) {
  std::uint64_t total = 0;
  for (const auto& entry : list_entries(archive)) {
    if (entry.type == '-' && std::filesystem::path(entry.normalized_path).extension() == ".json")
      total += entry.size_bytes;
  }
  return total;
}

// Every refusal and limit that the model archive page names, through the public Model(path).
void public_model_rows() {
  namespace fs = std::filesystem;
  const auto fixture = [](const std::string& rel) {
    return sima_test::model_archive_fixture_path(rel).string();
  };

  const fs::path scratch = fs::path(sima_test::make_temp_dir("model_archive_public"));
  require_model_refused("public_missing_archive", (scratch / "absent.tar.gz").string(),
                        error_codes::kModelNotFound, "does not exist");
  for (const char* name : {"bad.mpk", "bad.tgz", "bad.tar", "bad.gz", "bad.TAR.GZ"}) {
    write_empty_file(scratch / name);
    require_model_refused(std::string("public_extension_") + name, (scratch / name).string(),
                          error_codes::kIoParse, "must use .tar.gz");
  }
  require_model_refused("public_truncated", fixture("invalid/truncated_archive.tar.gz"),
                        error_codes::kIoParse, "invalid_archive");
  require_model_refused("public_absolute_path", fixture("invalid/absolute_path.tar.gz"),
                        error_codes::kIoParse, "absolute archive path");
  require_model_refused("public_parent_segment",
                        fixture("invalid/mixed_separator_traversal.tar.gz"), error_codes::kIoParse,
                        "parent traversal segment");
  require_model_refused("public_drive_prefix", fixture("invalid/path_traversal.tar.gz"),
                        error_codes::kIoParse, "drive-prefixed");
  require_model_refused("public_symlink", fixture("invalid/symlink_escape.tar.gz"),
                        error_codes::kIoParse, "link entries are forbidden");
  require_model_refused("public_hardlink", fixture("invalid/hardlink_escape.tar.gz"),
                        error_codes::kIoParse, "link entries are forbidden");
  require_model_refused("public_missing_mpk", fixture("invalid/missing_mpk.tar.gz"),
                        error_codes::kIoParse, "contains no mpk.json");
  require_model_refused("public_mpk_duplicate_key",
                        fixture("invalid/json_duplicate_keys_top.tar.gz"), error_codes::kIoParse,
                        "duplicate key");
  require_model_refused("public_mpk_depth", fixture("invalid/json_deep_nesting_256.tar.gz"),
                        error_codes::kIoParse, "depth exceeds limit");
  require_model_refused("public_mpk_invalid_json",
                        sima_test::make_malformed_model_archive_fixture("public_bad_mpk").tar_path,
                        error_codes::kIoParse, "schema_error");
  require_model_refused("public_no_model_binary",
                        make_loadable_fixture("public_no_binary", false).tar_path,
                        error_codes::kIoParse, "missing model binary");

  // Special entries next to an otherwise loadable package.
  const auto special = make_loadable_fixture("public_special");
  require_model_refused("public_device_entry", archive_tree(special, "device", " -C / dev/null"),
                        error_codes::kIoParse, "invalid_archive");
  require(::mkfifo((fs::path(special.root_dir) / "pipe").c_str(), 0600) == 0, "mkfifo");
  require_model_refused("public_fifo_entry", archive_tree(special, "fifo"), error_codes::kIoParse,
                        "unsupported tar entry type");

  // Other regular files load but are not extracted; the package lands in a private directory.
  const auto extra = make_loadable_fixture("public_skipped");
  sima_test::write_text_file(fs::path(extra.root_dir) / "docs" / "notes.txt", "notes");
  sima_test::write_text_file(fs::path(extra.root_dir) / "etc" / "build.log", "log");
  const std::string extra_tar = archive_tree(extra, "skipped");
  { simaai::neat::Model model(extra_tar); }
  const simaai::neat::internal::ModelPack pack(extra_tar);
  const fs::path package_root = fs::path(pack.etc_dir()).parent_path();
  for (const auto& it : fs::recursive_directory_iterator(package_root)) {
    const std::string name = it.path().filename().string();
    require(name != "notes.txt" && name != "build.log",
            "SEC_CASE=public_skip_other_files: extracted " + it.path().string());
  }
  bool private_root = false;
  for (fs::path dir = package_root; dir.has_relative_path(); dir = dir.parent_path()) {
    if (dir.filename().string().rfind("proc_run_", 0) != 0)
      continue;
    private_root = (fs::status(dir).permissions() &
                    (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none;
    break;
  }
  require(private_root, "SEC_CASE=public_private_directory: " + package_root.string() +
                            " is not inside a directory only its owner can open");
  // An unpacked directory is used as it is: a link, refused in an archive, loads here.
  fs::create_symlink("0_preproc.json", package_root / "etc" / "link.json");
  { simaai::neat::Model model(package_root.string()); }

  {
    sima_test::ScopedEnvVar reserve("SIMA_MPK_EXTRACT_MIN_FREE_BYTES", "1000000000000000000");
    require_model_refused("public_no_free_space", make_loadable_fixture("public_space").tar_path,
                          error_codes::kIoOpen, "insufficient free space");
  }

  // Entry limit: exactly 2,048 entries load, one more is refused.
  const auto many = make_loadable_fixture("public_entries");
  const std::size_t base_entries = entry_count(archive_tree(many, "count"));
  require(base_entries < 2048U, "SEC_CASE=public_entry_limit: base fixture too large");
  for (std::size_t i = base_entries; i < 2048U; ++i)
    sima_test::write_text_file(fs::path(many.root_dir) / ("f" + std::to_string(i) + ".txt"), "");
  const std::string at_limit = archive_tree(many, "at_limit");
  require(entry_count(at_limit) == 2048U, "SEC_CASE=public_entry_limit: expected 2048 entries");
  { simaai::neat::Model model(at_limit); }
  sima_test::write_text_file(fs::path(many.root_dir) / "over.txt", "");
  require_model_refused("public_entry_limit", archive_tree(many, "over_limit"),
                        error_codes::kIoOpen, "too many entries");

  // JSON limit: exactly 32 MiB of JSON in total loads, one byte more is refused.
  constexpr std::uint64_t kJsonLimit = 32ULL * 1024ULL * 1024ULL;
  const auto json = make_loadable_fixture("public_json");
  const std::uint64_t base_json = json_bytes(archive_tree(json, "count"));
  const fs::path padding = fs::path(json.root_dir) / "etc" / "padding.json";
  sima_test::write_text_file(padding, "{}" + std::string(kJsonLimit - base_json - 2U, ' '));
  const std::string json_at_limit = archive_tree(json, "at_limit");
  require(json_bytes(json_at_limit) == kJsonLimit, "SEC_CASE=public_json_limit: expected 32 MiB");
  { simaai::neat::Model model(json_at_limit); }
  sima_test::write_text_file(padding, "{}" + std::string(kJsonLimit - base_json - 1U, ' '));
  require_model_refused("public_json_limit", archive_tree(json, "over_limit"), error_codes::kIoOpen,
                        "total JSON bytes");
  fs::remove(padding);

  // The 8 GiB limits cannot be reached in a test: pin the defaults that Model(path) keeps.
  const ModelArchiveLoaderOptions defaults;
  constexpr std::size_t kEightGiB = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  require(
      defaults.max_archive_bytes == kEightGiB && defaults.max_inflated_archive_bytes == kEightGiB &&
          defaults.max_entry_bytes == kEightGiB && defaults.max_total_json_bytes == kJsonLimit &&
          defaults.max_entries == 2048U && defaults.max_json_depth == 64U,
      "SEC_CASE=public_limit_defaults: the model archive page names these limits");
  const auto require_limit = [&](const char* id, const ModelArchiveLoaderOptions& opt,
                                 const std::string& fragment) {
    std::string what;
    try {
      (void)ModelArchiveLoader::inspect(fixture("valid/basic_valid.tar.gz"), opt);
    } catch (const simaai::neat::internal::ModelArchiveError& e) {
      require(e.code() == ModelArchiveErrorClass::SizeLimitExceeded, std::string(id) + ": class");
      what = e.what();
    }
    require_contains(what, fragment, std::string("SEC_CASE=") + id);
  };
  ModelArchiveLoaderOptions archive_limit;
  archive_limit.max_archive_bytes = 64U;
  require_limit("limit_archive_bytes", archive_limit, "archive exceeds configured maximum size");
  ModelArchiveLoaderOptions inflated_limit;
  inflated_limit.max_inflated_archive_bytes = 64U;
  require_limit("limit_inflated_bytes", inflated_limit, "inflated archive exceeds");
  ModelArchiveLoaderOptions entry_limit;
  entry_limit.max_entry_bytes = 1U;
  require_limit("limit_entry_bytes", entry_limit, "archive entry exceeds maximum allowed size");
}

} // namespace

RUN_TEST("security_modelpack_matrix_test", ([] {
           namespace fs = std::filesystem;
           sima_test::model_archive_security::require_fixture_root_exists();

           struct Case {
             const char* id;
             const char* rel;
             ModelArchiveErrorClass code;
           };

           const std::vector<Case> matrix = {
               {"archive_path_traversal", "invalid/path_traversal.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"archive_absolute_path", "invalid/absolute_path.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"archive_mixed_separator", "invalid/mixed_separator_traversal.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"archive_symlink_escape", "invalid/symlink_escape.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"archive_hardlink_escape", "invalid/hardlink_escape.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"archive_truncated", "invalid/truncated_archive.tar.gz",
                ModelArchiveErrorClass::InvalidArchive},
               {"json_deep_nesting_256", "invalid/json_deep_nesting_256.tar.gz",
                ModelArchiveErrorClass::SchemaError},
               {"json_duplicate_keys_top", "invalid/json_duplicate_keys_top.tar.gz",
                ModelArchiveErrorClass::SchemaError},
               {"json_duplicate_keys_nested", "invalid/json_duplicate_keys_nested.tar.gz",
                ModelArchiveErrorClass::SchemaError},
               {"tar_duplicate_header_same_path", "invalid/duplicate_header_same_path.tar.gz",
                ModelArchiveErrorClass::InvalidArchive},
               {"tar_duplicate_header_safe_then_traversal",
                "invalid/duplicate_header_safe_then_traversal.tar.gz",
                ModelArchiveErrorClass::InvalidArchive},
               {"tar_checksum_corrupt_header", "invalid/checksum_corrupt_header.tar.gz",
                ModelArchiveErrorClass::InvalidArchive},
               {"tar_checksum_corrupt_body", "invalid/checksum_corrupt_body.tar.gz",
                ModelArchiveErrorClass::InvalidArchive},
               {"unicode_fullwidth_slash", "invalid/unicode_traversal_fullwidth_slash.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"unicode_division_slash", "invalid/unicode_traversal_division_slash.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"unicode_fullwidth_backslash",
                "invalid/unicode_traversal_fullwidth_backslash.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"unicode_confusable_dotdot", "invalid/unicode_confusable_dotdot.tar.gz",
                ModelArchiveErrorClass::PathTraversal},
               {"unicode_non_utf8_path_bytes", "invalid/non_utf8_path_bytes.tar.gz",
                ModelArchiveErrorClass::InvalidArchive},
           };

           for (const auto& tc : matrix) {
             run_security_case(tc.id, tc.rel, tc.code);
           }
           public_model_rows();

           ModelArchiveLoaderOptions tiny;
           tiny.max_archive_bytes = 8ULL * 1024ULL * 1024ULL;
           tiny.max_entry_bytes = 128ULL;
           tiny.max_total_json_bytes = 4ULL * 1024ULL;
           tiny.max_entries = 2048;
           run_security_case("archive_oversized_entry_tiny_limits",
                             "invalid/oversized_entry.tar.gz",
                             ModelArchiveErrorClass::SizeLimitExceeded, &tiny);

           // JSON size ceiling check for inspect path on valid archive.
           {
             ModelArchiveLoaderOptions json_ceiling;
             json_ceiling.max_archive_bytes = 16ULL * 1024ULL * 1024ULL;
             json_ceiling.max_entry_bytes = 8ULL * 1024ULL * 1024ULL;
             json_ceiling.max_total_json_bytes = 256ULL;
             json_ceiling.max_entries = 2048ULL;

             try {
               sima_test::model_archive_security::require_model_archive_error(
                   [&]() {
                     (void)ModelArchiveLoader::inspect(
                         sima_test::model_archive_fixture_path("valid/basic_valid.tar.gz").string(),
                         json_ceiling);
                   },
                   ModelArchiveErrorClass::SizeLimitExceeded,
                   "SEC_CASE=json_size_ceiling_valid_archive_inspect");
             } catch (const std::exception& e) {
               throw std::runtime_error(
                   std::string("SEC_CASE=json_size_ceiling_valid_archive_inspect ") + e.what());
             }
           }

           // SEC_CASE=archive_replaced_between_validation_and_extraction
           // multi_stage_valid differs from basic_valid in both member set and contents, so any
           // read of the replaced file would show up below.
           {
             const fs::path reference = fs::path(
                 ModelArchiveLoader::extract(
                     sima_test::model_archive_fixture_path("valid/basic_valid.tar.gz").string(),
                     sima_test::make_temp_dir("model_archive_swap_ref"))
                     .package_root);
             const fs::path swapped = fs::path(extract_with_archive_swapped_mid_load(
                 "valid/basic_valid.tar.gz", "valid/multi_stage_valid.tar.gz", "swap"));

             require(package_file_set(swapped) == package_file_set(reference),
                     "SEC_CASE=archive_replaced_between_validation_and_extraction: swapped "
                     "archive changed the extracted file set");
             for (const std::string& rel : package_file_set(reference)) {
               require(read_file(swapped / rel) == read_file(reference / rel),
                       "SEC_CASE=archive_replaced_between_validation_and_extraction: swapped "
                       "archive changed " +
                           rel);
             }
           }

           const fs::path ext_root = fs::path(sima_test::make_temp_dir("model_archive_bad_ext"));
           for (const char* ext : {".mpk", ".tgz", ".tar", ".gz"}) {
             const fs::path bad_path = ext_root / (std::string("bad") + ext);
             write_empty_file(bad_path);
             sima_test::model_archive_security::require_model_archive_error(
                 [&]() { (void)ModelArchiveLoader::inspect(bad_path.string()); },
                 ModelArchiveErrorClass::UnsupportedExtension,
                 std::string("unsupported archive extension ") + ext);
           }
         }));
