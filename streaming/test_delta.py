"""Test : écrire et relire une table Delta dans MinIO."""
from spark_session import get_spark

spark = get_spark("test_delta")
df = spark.createDataFrame([("T1", 100.0, 0), ("T2", 9999.0, 1)], ["transaction_id", "amount", "is_fraud"])
df.write.format("delta").mode("overwrite").save("s3a://bronze/_test")
spark.read.format("delta").load("s3a://bronze/_test").show()
print("OK : Delta + MinIO fonctionnent")
