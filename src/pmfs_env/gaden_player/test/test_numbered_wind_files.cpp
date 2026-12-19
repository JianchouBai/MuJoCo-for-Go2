#include <gtest/gtest.h>
#include "../src/numbered_wind_files.hpp"
#include <cstdlib>
#include <fstream>

class NumberedWindFiles : public ::testing::Test
{
protected:
    std::filesystem::path directory;
    void SetUp() override
    {
        char pattern[] = "/tmp/gaden-wind-order-XXXXXX";
        auto* path = mkdtemp(pattern);
        ASSERT_NE(path, nullptr);
        directory = path;
    }
    void TearDown() override { std::filesystem::remove_all(directory); }
    void file(const std::string& name) { std::ofstream(directory / name).put('x'); }
};

TEST_F(NumberedWindFiles, NumericIndexMatchesSnapshotRegardlessOfCreationOrder)
{
    for (int i : {11, 2, 8, 0, 12, 3, 10, 9, 5, 7, 1, 6, 4})
        file("wind_iteration_" + std::to_string(i));
    file("README.txt");
    const auto files = gaden_player::numberedWindFiles(directory);
    ASSERT_EQ(files.size(), 13u);
    for (size_t i = 0; i < files.size(); ++i)
        EXPECT_EQ(files[i].filename(), "wind_iteration_" + std::to_string(i));
}

TEST_F(NumberedWindFiles, RejectsMissingZero)
{
    file("wind_iteration_1");
    EXPECT_THROW(gaden_player::numberedWindFiles(directory), std::runtime_error);
}

TEST_F(NumberedWindFiles, RejectsGapInsteadOfShiftingLaterIndices)
{
    file("wind_iteration_0"); file("wind_iteration_2");
    EXPECT_THROW(gaden_player::numberedWindFiles(directory), std::runtime_error);
}

TEST_F(NumberedWindFiles, RejectsDuplicateNumericIndex)
{
    file("wind_iteration_0"); file("wind_iteration_00");
    EXPECT_THROW(gaden_player::numberedWindFiles(directory), std::runtime_error);
}

TEST_F(NumberedWindFiles, RejectsMalformedMatchingName)
{
    file("wind_iteration_0"); file("wind_iteration_1.bak");
    EXPECT_THROW(gaden_player::numberedWindFiles(directory), std::runtime_error);
}

TEST_F(NumberedWindFiles, RejectsEmptyWindDirectory)
{
    file("README.txt");
    EXPECT_THROW(gaden_player::numberedWindFiles(directory), std::runtime_error);
}

TEST_F(NumberedWindFiles, AcceptsSymlinksToInstalledWindData)
{
    file("recorded_wind");
    const auto link = directory / "wind_iteration_0";
    std::filesystem::create_symlink(directory / "recorded_wind", link);
    const auto files = gaden_player::numberedWindFiles(directory);
    ASSERT_EQ(files.size(), 1u);
    EXPECT_EQ(files.front(), link);
}

TEST_F(NumberedWindFiles, RejectsDirectoryWithFrameName)
{
    std::filesystem::create_directory(directory / "wind_iteration_0");
    EXPECT_THROW(gaden_player::numberedWindFiles(directory), std::runtime_error);
}

TEST_F(NumberedWindFiles, ExplicitWindDirectoryOverridesBothAutomaticLocations)
{
    const auto source = directory / "F/gas_simulations/F4";
    const auto shared = directory / "F/wind";
    std::filesystem::create_directories(source / "wind");
    std::filesystem::create_directory(directory / "wind");
    std::filesystem::create_directory(shared);
    EXPECT_EQ(gaden_player::resolveWindDirectory(source, shared), shared);
}

TEST_F(NumberedWindFiles, InvalidExplicitWindDirectoryNeverFallsBack)
{
    const auto source = directory / "F/gas_simulations/F4";
    std::filesystem::create_directories(source / "wind");
    EXPECT_THROW(gaden_player::resolveWindDirectory(source, directory / "missing"), std::runtime_error);
    file("regular_file");
    EXPECT_THROW(gaden_player::resolveWindDirectory(source, directory / "regular_file"), std::runtime_error);
}

TEST_F(NumberedWindFiles, UnsetWindDirectoryPreservesProjectThenSourceLookup)
{
    const auto source = directory / "F/gas_simulations/F4";
    EXPECT_THROW(gaden_player::resolveWindDirectory(source, {}), std::runtime_error);
    std::filesystem::create_directories(source / "wind");
    EXPECT_EQ(gaden_player::resolveWindDirectory(source, {}), source / "wind");
    std::filesystem::create_directory(directory / "wind");
    EXPECT_EQ(gaden_player::resolveWindDirectory(source, {}), directory / "wind");
}
