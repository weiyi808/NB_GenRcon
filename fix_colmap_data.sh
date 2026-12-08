DATASET=/media/b/workspace/projects/vision/GenRecon/testdata/m8

echo "$DATASET"

colmap model_converter \
    --input_path "$DATASET/rgb/sparse" \
    --output_path "$DATASET/sparse_txt" \
    --output_type TXT